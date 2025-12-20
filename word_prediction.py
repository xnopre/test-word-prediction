#!/usr/bin/env python3
"""
Programme de prédiction de mots utilisant GPT-2
"""

import argparse
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch


class WordPredictor:
    def __init__(self, model_name="gpt2"):
        """
        Initialise le prédicteur avec un modèle GPT-2

        Args:
            model_name: nom du modèle ('gpt2', 'gpt2-medium', 'gpt2-large')
        """
        print(f"Chargement du modèle {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        print("Tokenizer chargé avec succès...")
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.eval()
        print("Modèle chargé avec succès!\n")

    def predict(self, prompt, max_length=50, temperature=1.0, num_return_sequences=1, top_k=50, top_p=0.95):
        """
        Génère des prédictions de texte

        Args:
            prompt: texte de départ
            max_length: longueur maximale du texte généré (en tokens)
            temperature: contrôle la créativité (0.1-2.0, plus élevé = plus créatif)
            num_return_sequences: nombre de prédictions différentes
            top_k: nombre de tokens les plus probables à considérer
            top_p: sampling nucleus (entre 0 et 1)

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
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        results = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            results.append(text)

        return results


def main():
    parser = argparse.ArgumentParser(
        description="Prédiction de mots avec GPT-2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  python word_prediction.py "Il était une fois"
  python word_prediction.py "La science est" --num 3
  python word_prediction.py "Le chat" --temperature 0.7 --max-length 30
        """
    )

    parser.add_argument("prompt", type=str, help="Texte de départ pour la prédiction")
    parser.add_argument("--num", type=int, default=1, help="Nombre de prédictions à générer (défaut: 1)")
    parser.add_argument("--max-length", type=int, default=50, help="Longueur maximale en tokens (défaut: 50)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Température pour la génération (0.1-2.0, défaut: 1.0)")
    parser.add_argument("--top-k", type=int, default=50, help="Top-K sampling (défaut: 50)")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-P sampling (défaut: 0.95)")
    parser.add_argument("--model", type=str, default="gpt2",
                       choices=["gpt2", "gpt2-medium", "gpt2-large", "distilgpt2"],
                       help="Modèle à utiliser (défaut: gpt2)")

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
        top_p=args.top_p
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
