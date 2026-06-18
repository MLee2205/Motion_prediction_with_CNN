-----------------------------------------------------------------------------------------
# GUIDE D INFERENCE DU MODELE CNN-RNN POUR LA RECONNAISSANCE DES DOIGTS
-----------------------------------------------------------------------------------------

##  Informations
- **NomS & pRENOMS :** MEFFO TAHAFO LEA JECY
- **Matricule:** 22U2194
- **Spécialité :** MASTER 1 SPÉCIALITÉ DATASCIENCES 
- **Projet :** MOTION PREDICTION 



## Présentation

Ce script permet de tester une combinaison **CNN + RNN** pré-entraînée sur des séquences vidéo de comptage des doigts (0 à 5). Le modèle charge un CNN (ResNet50) pour extraire les caractéristiques visuelles de chaque image, puis un RNN (LSTM) pour prédire la séquence temporelle.

## Prérequis

- Python 3.8+
- PyTorch
- torchvision
- PIL
- NumPy

## Fonctionnement général

Le processus d'inférence se déroule en 5 étapes :

1. **Chargement des modèles** : chargement des poids pré-entraînés du CNN et du RNN
2. **Prétraitement des images** : redimensionnement, normalisation, conversion en tenseur
3. **Extraction des caractéristiques** : passage des images dans le CNN pour obtenir des vecteurs de 2048 dimensions
4. **Prédiction séquentielle** : passage des vecteurs dans le RNN pour prédire la séquence des doigts
5. **Affichage des résultats** : affichage visuel et comparaison avec la séquence attendue [0,1,2,3,4,5]

## Paramètres de la fonction

```python
test_specific_model(cnn_exp_name, rnn_exp_name, test_video_path)
```

# TEST POUR CUSTOM_4

test_specific_model("resnet50_custom_4", "resnet50_custom_4", "/content/drive/MyDrive/finger_project/frames/3")
