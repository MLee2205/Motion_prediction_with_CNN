
# Guide d'Inférence : Prédire les Prochaines Images d'une Vidéo

Ce guide explique comment utiliser la fonction `predict_next_frames` incluse dans le notebook pour réaliser une inférence (prédiction) sur une vidéo de test. 

L'objectif de ce code est de prendre un extrait d'une vidéo (les 5 premières frames par exemple), puis de demander au modèle de **prédire l'images suivantes**.

---

## 1. Prérequis et Initialisation

Avant de lancer l'inférence, vous devez vous assurer que les éléments suivants sont chargés en mémoire du notebook :

1.  **Le modèle CNN (`feature_extractor`) :** Il sert à convertir les images en vecteurs mathématiques (features).
2.  **Le modèle RNN (`best_rnn_model`) :** Le réseau LSTM entraîné qui va prédire la suite temporelle.
3.  **La fonction utilitaire (`find_closest_image`) :** Qui permet de retrouver la vraie image correspondant au vecteur prédit via la similarité cosinus.
4.  **Une vidéo de test :** Un fichier `.mp4` contenant un geste de la main.

---

## 2. Comment fonctionne le code d'inférence ?

Voici l'explication étape par étape de ce que fait la fonction `predict_next_frames` :

1.  **Extraction vidéo :** Le code utilise OpenCV (`cv2.VideoCapture`) pour lire la vidéo `.mp4` image par image. Il les redimensionne à `224x224` et les prétraite avec `preprocess_input` de ResNet50.
2.  **Vectorisation :** Toutes les images de la vidéo sont passées dans le CNN (`feature_extractor`) pour obtenir un tableau contenant toutes les features de la vidéo.
3.  **Initialisation de la séquence :** Le code sélectionne une séquence de départ (par exemple, 5 images à partir de l'index 10).
4.  **Prédiction :**
    * Le RNN prend les 5 features actuelles et prédit la $6^{ème}$.
5.  **Décodage Visuel :** Pour chaque feature prédite par le RNN, la fonction `find_closest_image` cherche dans les features originales de la vidéo l'image qui lui ressemble le plus (similarité cosinus).
6.  **Affichage :** Matplotlib affiche côte à côte : les images d'entrée (le "Passé"), la vraie image suivante (pour comparer), et l'image prédite.

---

## 3. Comment utiliser le code (Exemple Personnalisable)

Vous pouvez copier, coller et modifier ce bloc dans votre notebook pour lancer une prédiction sur la vidéo de votre choix.

```python
# ============================================================
# PARAMÉTRAGE DE L'INFÉRENCE
# ============================================================
import os
import random
from glob import glob

# 1. Spécifiez le chemin de la vidéo que vous voulez tester
# Soit vous prenez une vidéo au hasard dans votre dossier...
video_a_tester = random.choice(glob(os.path.join(VIDEOS_PATH, "*.mp4")))

# ... Soit vous forcez une vidéo spécifique :
# video_a_tester = "/content/drive/MyDrive/mon_dossier/ma_video_test.mp4"

# 2. À partir de quelle frame voulez-vous commencer à prédire ?
# Index 0 = le tout début de la vidéo.
index_de_depart = 10 

# 3. Combien d'images futures voulez-vous que le modèle invente ?
nombre_images_a_predire = 3

print(f"Vidéo chargée : {os.path.basename(video_a_tester)}")
print(f"Le modèle va analyser {SEQUENCE_LENGTH} images (à partir de l'index {index_de_depart})")
print(f"Et va tenter de prédire les {nombre_images_a_predire} images suivantes.")

# ============================================================
# LANCEMENT DE LA PRÉDICTION
# ============================================================
predict_next_frames(
    rnn_model = best_rnn_model,                   # le LSTM entraîné
    feature_extractor = feature_extractor_for_viz, # le modèle CNN ( niveau Shallow)
    video_path = video_a_tester,
    start_frame_index = index_de_depart,
    n_frames = nombre_images_a_predire,           # Nombre de frames futures à générer
    sequence_length = SEQUENCE_LENGTH,            # Taille de l'historique (ex: 5)
    img_size = IMG_SIZE                           # Taille de l'image (224)
)
```

### A Savoir :
* **Si vous avez une erreur "La vidéo est trop courte..." :** Cela signifie que votre `index_de_depart` est trop grand ou que la vidéo est trop courte. Baissez `index_de_depart` (mettez 0) ou réduisez le nombre d'images à prédire.
