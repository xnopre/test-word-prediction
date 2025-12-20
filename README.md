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

La première fois que vous exécuterez le programme, le modèle GPT-2 sera téléchargé automatiquement (environ 500 Mo).

## Utilisation

### Utilisation de base

```bash
python word_prediction.py "Il était une fois"
```

### Options disponibles

- `--num` : Nombre de prédictions différentes à générer (défaut: 1)
- `--max-length` : Longueur maximale du texte généré en tokens (défaut: 50)
- `--temperature` : Contrôle la créativité (0.1 = conservateur, 2.0 = très créatif, défaut: 1.0)
- `--top-k` : Nombre de tokens les plus probables à considérer (défaut: 50)
- `--top-p` : Sampling nucleus entre 0 et 1 (défaut: 0.95)
- `--model` : Modèle à utiliser (gpt2, gpt2-medium, gpt2-large, distilgpt2)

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

Utiliser un modèle plus léger (plus rapide) :
```bash
python word_prediction.py "Bonjour" --model distilgpt2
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

- **gpt2** : Modèle standard (~500 Mo) - bon équilibre
- **distilgpt2** : Version légère (~350 Mo) - plus rapide, un peu moins précis
- **gpt2-medium** : Modèle moyen (~1.5 Go) - meilleure qualité
- **gpt2-large** : Grand modèle (~3 Go) - meilleure qualité mais plus lent

## Notes

- GPT-2 est entraîné principalement sur du texte anglais, les résultats peuvent être moins bons en français
- Pour de meilleurs résultats en français, vous pourriez utiliser des modèles comme "gpt2-french" ou "camembert"
- Le premier lancement télécharge le modèle et peut prendre quelques minutes

## Améliorations possibles

- Support de modèles français (GPT-2 French, CamemBERT)
- Interface web avec Flask/FastAPI
- Sauvegarde des prédictions dans un fichier
- Mode interactif pour continuer la génération
- Comparaison de plusieurs modèles côte à côte

## Licence

Projet éducatif libre d'utilisation.
