# Prédiction de Mots avec GPT-2

Programme simple de prédiction et complétion de texte utilisant le modèle GPT-2.

## Description

Ce projet permet de tester la prédiction de mots à partir d'un début de texte en utilisant des modèles de langage GPT-2 pré-entraînés. Idéal pour l'apprentissage et la démonstration des capacités du traitement du langage naturel (NLP).

## Installation

### Prérequis

- Python 3.8 ou supérieur
- pip

### Étapes d'installation

1. Clonez ou téléchargez ce projet

2. Installez les dépendances :
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. (Optionnel) Configurez le modèle par défaut :
```bash
# Copiez le fichier exemple (si nécessaire)
cp .env.example .env
# Éditez .env et décommentez/modifiez MODEL_NAME selon vos besoins
```

La première fois que vous exécuterez le programme, le modèle choisi sera téléchargé automatiquement (taille variable selon le modèle).

## Utilisation

### Utilisation de base

```bash
python word_prediction.py "Il était une fois"
```

### Options disponibles

- `--num` : Nombre de prédictions différentes à générer (défaut: 1)
- `--max-length` : Longueur maximale du texte généré en tokens (défaut: 50)
- `--temperature` : Contrôle la créativité (0.1 = conservateur, 2.0 = très créatif, défaut: 0.7)
- `--top-k` : Nombre de tokens les plus probables à considérer (défaut: 30)
- `--top-p` : Sampling nucleus entre 0 et 1 (défaut: 0.9)
- `--model` : Modèle à utiliser (voir section "Modèles disponibles" ci-dessous, défaut: configuré dans .env ou gpt2)

### Exemples

Génération simple :
```bash
python word_prediction.py "La science est"
```

Générer 3 prédictions différentes :
```bash
python word_prediction.py "Il était une fois" --num 3
```

Texte plus long et créatif :
```bash
python word_prediction.py "Dans un monde lointain" --max-length 100 --temperature 1.5
```

Texte plus conservateur et prévisible :
```bash
python word_prediction.py "Le chat" --temperature 0.5 --max-length 30
```

Utiliser un modèle français (recommandé pour le français) :
```bash
python word_prediction.py "Bonjour, comment allez-vous" --model asi/gpt-fr-cased-small
```

Comparer plusieurs modèles :
```bash
python word_prediction.py "La vie est" --model asi/gpt-fr-cased-base --num 3
```

## Comprendre les paramètres

### Temperature
- **0.1-0.5** : Prédictions conservatrices et cohérentes
- **0.7-1.0** : Équilibre entre créativité et cohérence
- **1.2-2.0** : Prédictions très créatives mais potentiellement moins cohérentes

### Max Length
- Nombre maximum de tokens (mots et sous-mots) générés
- 50 tokens ≈ 30-40 mots en français

### Nombre de séquences
- Permet de comparer différentes continuations possibles du même texte de départ

## Modèles disponibles

### Modèles français (recommandés pour le français)

- **asi/gpt-fr-cased-small** : Léger et rapide (~80 Mo) - bon pour tester rapidement
- **asi/gpt-fr-cased-base** : Standard (~500 Mo) - meilleur équilibre qualité/performance
- **bigscience/bloom-560m** : Multilingue (~1.1 Go) - très bon en français
- **bigscience/bloom-1b1** : Grand modèle multilingue (~2.5 Go) - excellente qualité

### Modèles anglais (moins performants en français)

- **gpt2** : Modèle standard (~500 Mo) - bon équilibre pour l'anglais
- **distilgpt2** : Version légère (~350 Mo) - plus rapide, moins précis
- **gpt2-medium** : Modèle moyen (~1.5 Go) - meilleure qualité
- **gpt2-large** : Grand modèle (~3 Go) - excellente qualité mais plus lent

## Notes

- **Pour le français** : Utilisez les modèles `asi/gpt-fr-*` ou `bigscience/bloom-*` pour de bien meilleurs résultats
- **Configuration** : Le modèle par défaut peut être défini dans le fichier `.env` pour éviter de le spécifier à chaque fois
- Le premier lancement télécharge le modèle et peut prendre quelques minutes selon la taille du modèle
- Les paramètres par défaut (temperature=0.7, top_k=30, top_p=0.9) ont été optimisés pour un bon équilibre entre créativité et cohérence

## Améliorations possibles

- Interface web avec Flask/FastAPI
- Sauvegarde des prédictions dans un fichier
- Mode interactif pour continuer la génération
- Comparaison de plusieurs modèles côte à côte
- Support de modèles encore plus grands (Mistral, Llama, etc.)
- Ajout de contraintes de génération (longueur fixe, fin de phrase, etc.)

## Licence

Projet éducatif libre d'utilisation.
