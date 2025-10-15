# Chatbot Juridique Marocain : LLM Fine-Tuné avec RAG pour le Droit Marocain

Ce projet est une solution complète pour créer un chatbot juridique spécialisé dans le droit marocain, en arabe. Il utilise un modèle de langage large (LLM) fine-tuné sur des données juridiques marocaines, combiné à un système de Retrieval-Augmented Generation (RAG) pour fournir des réponses précises et contextuelles basées sur des documents légaux officiels.

Le projet est structuré autour de quatre notebooks Jupyter exécutables sur Google Colab (gratuit ou avec GPU). Il couvre le téléchargement de données, la préparation, le fine-tuning d'un modèle LLM, et le déploiement d'une interface utilisateur via Gradio.

## Description du Projet

Le chatbot est conçu pour répondre à des questions juridiques en arabe, en s'appuyant sur :
- **Un dataset JSON** de 1913 exemples (instructions, inputs, outputs) pour le fine-tuning.
- **240 documents PDF légaux** extraits du site du Conseil Supérieur du Pouvoir Judiciaire (CSPJ.ma), utilisés pour le RAG.
- **Modèle de base** : Mistral-7B-Instruct-v0.1 (ou similaire, adapté pour l'arabe).
- **Technologies clés** :
  - Fine-tuning avec QLoRA (efficace pour les ressources limitées comme Colab).
  - Embeddings multilingues pour la recherche vectorielle (Sentence Transformers).
  - Indexation FAISS pour une recherche rapide dans les documents.
  - Interface Gradio pour un chatbot interactif.

Le système est optimisé pour le droit marocain (ex. : contrats, héritage, code pénal), mais peut être étendu. **Avertissement** : Ce outil est éducatif/informatif seulement. Consultez un professionnel pour des conseils légaux.

## Fonctionnalités Principales

- **Téléchargement Automatisé de PDFs** : Extraction d'URLs depuis une page HTML ou une liste manuelle, téléchargement en batch avec gestion des erreurs.
- **Préparation des Données** :
  - Validation et formatage d'un dataset JSON pour le fine-tuning.
  - Extraction de texte des PDFs (support arabe via PyMuPDF).
  - Découpage en chunks (500 caractères avec chevauchement).
  - Création d'embeddings et index FAISS pour RAG.
- **Fine-Tuning du Modèle** :
  - Utilisation de QLoRA pour fine-tuner Mistral-7B sur 1913 exemples.
  - Entraînement sur 3 epochs avec optimisation mémoire (4-bit quantization).
- **Intégration RAG et Déploiement** :
  - Recherche sémantique dans les documents pour enrichir les prompts.
  - Génération de réponses avec citations des sources.
  - Interface Gradio : Chatbot RTL (arabe), affichage des sources, exemples de questions.
- **Performances** :
  - Recherche rapide (top-3 chunks pertinents).
  - Génération : Température 0.7, max 512 tokens.
  - Compatible Colab gratuit (T4 GPU pour fine-tuning).

## Architecture Globale

1. **Acquisition des Données** (Notebook 1) : Téléchargement de PDFs depuis CSPJ.ma.
2. **Préparation** (Notebook 2) : JSON pour fine-tuning + PDFs chunkés en embeddings FAISS.
3. **Fine-Tuning** (Notebook 3) : QLoRA sur Mistral-7B.
4. **Déploiement** (Notebook 4) : RAG + Modèle fine-tuné + Interface Gradio.

```
Données Brutes (PDFs + JSON) → Préparation (Chunks + Embeddings) → Fine-Tuning (QLoRA) → RAG (FAISS + Sentence Transformers) → Chatbot (Gradio)
```

## Prérequis

- **Environnement** : Google Colab (recommandé, avec GPU gratuit pour fine-tuning).
- **Dépendances** (installées dans les notebooks) :
  - Python 3.8+.
  - Bibliothèques : `transformers`, `peft`, `bitsandbytes`, `trl`, `datasets`, `sentence-transformers`, `faiss-cpu`, `gradio`, `pymupdf`, `torch`.
- **Accès** : Compte Google Drive pour sauvegarder les modèles/checkpoints (montage via `drive.mount`).
- **Données** :
  - Fichier JSON : ~1913 exemples juridiques (fourni ou généré).
  - PDFs : Téléchargés depuis https://www.cspj.ma/bibliotheque/legislations.

**Ressources Hardware** :
- Fine-Tuning : GPU T4 (16GB VRAM).
- Inférence : CPU/GPU basique.

## Installation

1. **Ouvrir les Notebooks sur Colab** :
   - Copiez les notebooks fournis (`Download_Pdfs_URLs.ipynb`, `Preparing_Data.ipynb`, `Fine_tuning.ipynb`, `LLM_Loi_Maroc.ipynb`).
   - Exécutez-les séquentiellement.

2. **Installer les Dépendances** :
   - Chaque notebook inclut des commandes `!pip install` pour les bibliothèques nécessaires.
   - Note : Redémarrez le kernel après l'installation de PyTorch dans `Fine_tuning.ipynb`.

3. **Montage Google Drive** :
   - Dans chaque notebook : `from google.colab import drive; drive.mount('/content/drive')`.
   - Chemins par défaut : `/content/drive/MyDrive/`.

## Utilisation

Exécutez les notebooks dans l'ordre suivant :

### 1. Téléchargement des PDFs (`Download_Pdfs_URLs.ipynb`)
   - **Objectif** : Télécharger ~240 PDFs légaux depuis CSPJ.ma.
   - **Étapes** :
     - Méthode 1 : Téléchargez la page HTML de https://www.cspj.ma/bibliotheque/legislations, uploadez-la via Colab.
     - Méthode 2 : Fournissez une liste manuelle d'URLs.
   - **Fonctionnalités** :
     - Extraction d'URLs via BeautifulSoup.
     - Téléchargement avec `requests` (headers pour simuler un navigateur).
     - Gestion : Barre de progression (`tqdm`), vérification PDF, pauses pour éviter bans.
     - Sortie : Dossier `legislations_cspj` + ZIP optionnel.
   - **Exemple d'Utilisation** :
     ```python:disable-run
     urls = ['https://www.cspj.ma/path/to/document1.pdf', ...]
     telecharger_liste_pdfs(urls, 'legislations_cspj')
     ```
   - **Conseils** : Utilisez l'inspecteur du navigateur (F12) pour extraire les URLs.

### 2. Préparation des Données (`Preparing_Data.ipynb`)
   - **Objectif** : Préparer le dataset pour fine-tuning et RAG.
   - **Étapes** :
     - Charger/Valider JSON : 1913 exemples → Format Alpaca pour Mistral.
     - Extraire texte PDFs : Utilise `fitz` (PyMuPDF) avec normalisation arabe.
     - Chunking : `RecursiveCharacterTextSplitter` (chunk_size=500, overlap=100).
     - Embeddings : `paraphrase-multilingual-mpnet-base-v2`.
     - Index FAISS : IndexFlatL2 pour recherche vectorielle.
   - **Sorties** :
     - `prepared_dataset.json` (pour fine-tuning).
     - `document_chunks.json` + `faiss_index.index` + `embeddings.npy` (pour RAG).
   - **Statistiques Typiques** :
     - JSON : ~1913 exemples valides.
     - PDFs : ~240 documents → Milliers de chunks.
   - **Test** : Recherche sémantique sur une query exemple (ex. : "شروط العقد").

### 3. Fine-Tuning (`Fine_tuning.ipynb`)
   - **Objectif** : Fine-tuner Mistral-7B sur le dataset JSON.
   - **Étapes** :
     - Chargement : Modèle en 4-bit (`BitsAndBytesConfig`).
     - LoRA : `r=64`, `alpha=128`, ciblant attention layers.
     - Training : 3 epochs, batch=8, gradient accumulation=4.
     - Sauvegarde : Checkpoints + Modèle fusionné.
   - **Configuration** :
     - Optimizer : paged_adamw_8bit.
     - LR : 2e-4 avec scheduler cosine.
   - **Exemple** : Entraînement sur 1721 train / 192 eval.
   - **Temps** : ~2-3 heures sur T4 GPU.
   - **Sortie** : Dossier `/finetuned_mistral` prêt pour inférence.

### 4. Déploiement du Chatbot (`LLM_Loi_Maroc.ipynb`)
   - **Objectif** : Intégrer RAG et déployer via Gradio.
   - **Étapes** :
     - Charger : Modèle fine-tuné + Index FAISS + Chunks.
     - RAG : Recherche top-K chunks → Enrichissement du prompt.
     - Génération : Pipeline HuggingFace avec sampling.
     - Interface : Gradio avec RTL, affichage sources, boutons clear/submit.
   - **Exemple de Prompt RAG** :
     ```
     System: أنت مساعد قانوني... استخدم المعلومات المقدمة.
     User: السؤال + Context des chunks.
     ```
   - **Lancement** : `demo.launch(share=True)` → Lien public (72h).
   - **Tests** : Questions comme "شروط العقد" → Réponse + Sources.

## Contribuer

Améliorations possibles :
- Ajout de plus de PDFs/Datasets.
- Support pour d'autres LLMs (ex. : Llama-3).

## Problèmes Connus & Dépannage

- **VRAM Insuffisante** : Utilisez Colab Pro si T4 échoue. Réduisez batch_size.
- **Téléchargement PDFs** : Si bloqué, ajoutez proxies ou pauses plus longues.
- **Arabe RTL** : Assurez-vous que Gradio gère bien le RTL (CSS personnalisé inclus).
- **Erreurs HuggingFace** : Vérifiez les versions (ex. : Transformers 4.45.2).

## Crédits

- Développé par : Abdelaali AIT IDAR.
- Basé sur : HuggingFace Transformers, PEFT, Sentence Transformers, FAISS.
- Données : CSPJ.ma (public domain pour usages éducatifs).

Pour questions : Ouvrez une issue ou contactez abdelaali.aitidar@gmail.com.
