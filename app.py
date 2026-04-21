from sklearn.decomposition import PCA
from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression # On ajoute LogisticRegression ici
import numpy as np
import os, io, base64

app = Flask(__name__)
DATA_FILE = 'donnees_collectees.csv'

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/collecte', methods=['POST'])
def collecte():
    try:
        nouvelle_donnee = {
            'age': float(request.form.get('age')),
            'sommeil': float(request.form.get('sommeil')),
            'ecran': float(request.form.get('ecran')),
            'sexe': request.form.get('sexe')
        }
        df = pd.DataFrame([nouvelle_donnee])
        df.to_csv(DATA_FILE, mode='a', header=not os.path.exists(DATA_FILE), index=False)
        return "<h1>Donnée enregistrée !</h1><a href='/analyse'>Voir l'Analyse</a> ou <a href='/'>Ajouter</a>"
    except Exception as e:
        return f"Erreur : {e}"

@app.route('/analyse')
def analyse():
    if not os.path.exists(DATA_FILE):
        return "Pas encore de données. <a href='/'>Retour</a>"
    
    df = pd.read_csv(DATA_FILE)
    if len(df) < 3: # On demande 3 données pour que la classification ait un sens
        return "Ajoute au moins 3 entrées pour l'analyse. <a href='/'>Retour</a>"

    # --- 1. RÉGRESSION LINÉAIRE (Chapitre 1 & 2) ---
    X_reg = df[['ecran']]
    y_reg = df['sommeil']
    modele_reg = LinearRegression()
    modele_reg.fit(X_reg, y_reg)
    
    # Prédiction pour 10h d'écran
    pred_sommeil = modele_reg.fit(X_reg, y_reg).predict([[10]])[0]

    # --- 2. CLASSIFICATION SUPERVISÉE (Chapitre 4) ---
    # On crée une règle simple : si sommeil >= 7h, l'état est "Zen" (1), sinon "Fatigué" (0)
    df['target'] = df['sommeil'].apply(lambda x: 1 if x >= 7 else 0)
    
    X_clf = df[['age', 'ecran']]
    y_clf = df['target']
    
    modele_clf = LogisticRegression()
    modele_clf.fit(X_clf, y_clf)
    
    # On prédit l'état pour un jeune de 20 ans avec 10h d'écran
    pred_classe = modele_clf.predict([[20, 10]])[0]
    etat_final = "Zen" if pred_classe == 1 else "Fatigué"

    # --- 3. GRAPHIQUE ---
    plt.figure(figsize=(8, 5))
    plt.scatter(X_reg, y_reg, color='blue', label='Données')
    # Tracer la ligne de régression
    X_ligne = np.linspace(X_reg.min(), X_reg.max(), 100).reshape(-1, 1)
    plt.plot(X_ligne, modele_reg.predict(X_ligne), color='red', label='Ligne de Régression')
    plt.xlabel('Heures d\'écran')
    plt.ylabel('Heures de sommeil')
    plt.legend()
    
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    # --- PARTIE RÉDUCTION DE DIMENSION (ACP) ---
    # On sélectionne les colonnes numériques
    donnees_pour_pca = df[['age', 'sommeil', 'ecran']]
    
    # On crée l'outil de compression (PCA)
    mon_pca = PCA(n_components=2) # On réduit à 2 dimensions
    mon_pca.fit(donnees_pour_pca)
    
    # On calcule combien d'info on a gardé (en %)
    info_gardee = round(sum(mon_pca.explained_variance_ratio_) * 100, 2) 
    
    return render_template('dashboard.html', 
                           graph_url=f"data:image/png;base64,{plot_url}", 
                           prediction=round(pred_sommeil, 2),
                           etat_predit=etat_final,
                           compression=info_gardee) # On ajoute ça ici
   
if __name__ == '__main__':
    app.run(debug=True)