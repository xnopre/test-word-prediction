#!/usr/bin/env python3
"""
Programme de prédiction de mots utilisant des modèles de langage
"""

import argparse
import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Charger les variables d'environnement
load_dotenv()


class WordPredictor:
    def __init__(self, model_name="gpt2"):
        """
        Initialise le prédicteur avec un modèle de langage

        Args:
            model_name: nom du modèle (gpt2, asi/gpt-fr-cased-small, etc.)
        """
        print(f"Chargement du modèle {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Configurer le pad_token si nécessaire
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Tokenizer chargé avec succès...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            use_safetensors=True
        )
        self.model.eval()
        print("Modèle chargé avec succès!\n")

    def predict(self, prompt, max_length=50, temperature=1.0, num_return_sequences=1, top_k=50, top_p=0.95, repetition_penalty=1.2):
        """
        Génère des prédictions de texte

        Args:
            prompt: texte de départ
            max_length: longueur maximale du texte généré (en tokens)
            temperature: contrôle la créativité (0.1-2.0, plus élevé = plus créatif)
            num_return_sequences: nombre de prédictions différentes
            top_k: nombre de tokens les plus probables à considérer
            top_p: sampling nucleus (entre 0 et 1)
            repetition_penalty: pénalité pour les répétitions (1.0 = pas de pénalité, 1.2 recommandé)

        Returns:
            Liste de textes générés
        """
        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                num_return_sequences=num_return_sequences,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        results = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            text = self._ensure_sentence_end(text)
            results.append(text)

        return results

    def _ensure_sentence_end(self, text):
        """
        Tronque le texte pour s'assurer qu'il se termine par une fin de phrase complète

        Args:
            text: texte à traiter

        Returns:
            Texte tronqué se terminant par une fin de phrase (. ! ?)
        """
        # Caractères de fin de phrase
        sentence_endings = ['.', '!', '?']

        # Si le texte se termine déjà par une fin de phrase, on le retourne tel quel
        if text and text[-1] in sentence_endings:
            return text

        # Chercher la dernière fin de phrase dans le texte
        last_pos = -1
        for ending in sentence_endings:
            pos = text.rfind(ending)
            if pos > last_pos:
                last_pos = pos

        # Si on a trouvé une fin de phrase, tronquer après celle-ci
        if last_pos != -1:
            return text[:last_pos + 1]

        # Si aucune fin de phrase n'est trouvée, retourner le texte tel quel
        # (cela peut arriver si la génération est très courte)
        return text


def main():
    # Récupérer le modèle par défaut depuis .env ou utiliser gpt2
    default_model = os.getenv("MODEL_NAME", "gpt2")

    parser = argparse.ArgumentParser(
        description="Prédiction de mots avec des modèles de langage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  python word_prediction.py "Il était une fois"
  python word_prediction.py "La science est" --num 3
  python word_prediction.py "Le chat" --temperature 0.7 --max-length 30
  python word_prediction.py "Bonjour" --model asi/gpt-fr-cased-base
        """
    )

    parser.add_argument("prompt", type=str, help="Texte de départ pour la prédiction")
    parser.add_argument("--num", type=int, default=1, help="Nombre de prédictions à générer (défaut: 1)")
    parser.add_argument("--max-length", type=int, default=50, help="Longueur maximale en tokens (défaut: 50)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Température pour la génération (0.1-2.0, défaut: 0.7)")
    parser.add_argument("--top-k", type=int, default=30, help="Top-K sampling (défaut: 30)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P sampling (défaut: 0.9)")
    parser.add_argument("--repetition-penalty", type=float, default=1.2, help="Pénalité de répétition (1.0 = aucune, 1.2 recommandé, défaut: 1.2)")
    parser.add_argument("--model", type=str, default=default_model,
                       choices=[
                           # Modèles français
                           "asi/gpt-fr-cased-small",
                           "asi/gpt-fr-cased-base",
                           "bigscience/bloom-560m",
                           "bigscience/bloom-1b1",
                           # Modèles anglais
                           "gpt2",
                           "gpt2-medium",
                           "gpt2-large",
                           "distilgpt2"
                       ],
                       help=f"Modèle à utiliser (défaut: {default_model}, configurable via .env)")

    args = parser.parse_args()

    # Créer le prédicteur
    predictor = WordPredictor(model_name=args.model)

    # Afficher les paramètres
    print("=" * 60)
    print(f"Texte de départ: '{args.prompt}'")
    print(f"Paramètres: température={args.temperature}, max_length={args.max_length}")
    print("=" * 60)
    print()

    # Générer les prédictions
    results = predictor.predict(
        prompt=args.prompt,
        max_length=args.max_length,
        temperature=args.temperature,
        num_return_sequences=args.num,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty
    )

    # Afficher les résultats
    if len(results) == 1:
        print("Prédiction:")
        print("-" * 60)
        print(results[0])
        print("-" * 60)
    else:
        for i, result in enumerate(results, 1):
            print(f"Prédiction {i}:")
            print("-" * 60)
            print(result)
            print("-" * 60)
            print()


if __name__ == "__main__":
    main()
