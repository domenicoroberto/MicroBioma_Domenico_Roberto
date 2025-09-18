"""
SAE + Random Forest - Modulo Permutation Importance
Calcola Permutation Importance sulle dimensioni latenti e mappa back ai batteri
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class OptimizedSAE(nn.Module):
    """Architettura SAE identica al training"""

    def __init__(self, input_shape, encoder_shape0, encoder_shape1, alpha, dropout_rate=0.3):
        super(OptimizedSAE, self).__init__()
        self.alpha = alpha

        self.encoder = nn.Sequential(
            nn.Linear(input_shape, encoder_shape0),
            nn.BatchNorm1d(encoder_shape0),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(encoder_shape0, encoder_shape1),
            nn.BatchNorm1d(encoder_shape1),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2)
        )

        self.decoder = nn.Sequential(
            nn.Linear(encoder_shape1, encoder_shape0),
            nn.BatchNorm1d(encoder_shape0),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(encoder_shape0, input_shape)
        )

        self.classifier = nn.Sequential(
            nn.Linear(encoder_shape1, encoder_shape1 // 2),
            nn.BatchNorm1d(encoder_shape1 // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(encoder_shape1 // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        classification = self.classifier(latent)
        return reconstruction, classification

    def encode(self, x):
        return self.encoder(x)


class SAEPermutationExplainer:
    def __init__(self, sae_model_path, rf_model_path, output_dir='./results_sae_permutation'):
        self.sae_model_path = sae_model_path
        self.rf_model_path = rf_model_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sae_model = None
        self.rf_model = None

        logger.info(f"SAE Permutation Explainer initialized - Output: {self.output_dir}")

    def load_microbiome_dataset(self, csv_path):
        """Carica dataset con preprocessing identico al training"""
        logger.info(f"Caricamento dataset da: {csv_path}")
        df = pd.read_csv(csv_path)

        metadata_cols = [
            'SampleID', 'SubjectID', 'Diagnosis', 'Study', 'Country',
            'Age', 'Gender', 'BMI', 'Total_reads', 'Reads_after_QC',
            'used_read_count_percentage', '16S_Region', 'Seq_platform'
        ]

        bacterial_features = [c for c in df.columns if c not in metadata_cols]
        df_bin = df[df['Diagnosis'].isin(['Normal', 'Cancer'])].copy()

        X = df_bin[bacterial_features].values.astype(np.float32)
        y = df_bin['Diagnosis'].map({'Normal': 0, 'Cancer': 1}).values

        if np.isnan(X).any():
            X = np.nan_to_num(X, nan=0.0)

        # Preprocessing identico al training
        feature_vars = np.var(X, axis=0)
        high_var_mask = feature_vars > np.percentile(feature_vars, 10)
        X = X[:, high_var_mask]
        bacterial_features = [bacterial_features[i] for i, keep in enumerate(high_var_mask) if keep]

        logger.info(f"Dataset preparato: {X.shape} - {len(bacterial_features)} features")
        return X, y, bacterial_features

    def load_models(self):
        """Carica SAE e RF"""
        # Carica SAE
        logger.info(f"Caricamento SAE da: {self.sae_model_path}")
        ckpt = torch.load(self.sae_model_path, map_location=self.device)

        input_dim = int(ckpt['input_dim'])
        encoder_shape0 = int(ckpt['encoder_shape0'])
        encoder_shape1 = int(ckpt['encoder_shape1'])
        alpha = float(ckpt.get('alpha', 0.5))
        dropout_rate = float(ckpt.get('dropout_rate', 0.3))

        self.sae_model = OptimizedSAE(input_dim, encoder_shape0, encoder_shape1, alpha, dropout_rate).to(self.device)
        self.sae_model.load_state_dict(ckpt['model_state_dict'], strict=False)
        self.sae_model.eval()

        # Carica RF
        logger.info(f"Caricamento RF da: {self.rf_model_path}")
        with open(self.rf_model_path, 'rb') as f:
            self.rf_model = pickle.load(f)

        logger.info("Modelli caricati con successo")

    def encode_latent(self, X, batch_size=64):
        """Estrae rappresentazioni latenti"""
        latents = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch = torch.from_numpy(X[i:i + batch_size]).float().to(self.device)
                z = self.sae_model.encode(batch)
                latents.append(z.detach().cpu().numpy())

        Z = np.vstack(latents)
        logger.info(f"Latenti estratte: {Z.shape}")
        return Z

    def calculate_permutation_importance(self, Z, y, n_repeats=10, test_size=0.3):
        """Calcola Permutation Importance sulle dimensioni latenti"""
        logger.info("Calcolo Permutation Importance...")

        # Allinea dimensioni se necessario
        n_rf_features = getattr(self.rf_model, 'n_features_in_', Z.shape[1])
        if Z.shape[1] != n_rf_features:
            Z = Z[:, :n_rf_features]

        # Split per test più robusto
        _, Z_test, _, y_test = train_test_split(Z, y, test_size=test_size, stratify=y, random_state=42)

        # Usa subset se dataset è grande (per velocizzare)
        if len(Z_test) > 1000:
            indices = np.random.choice(len(Z_test), 1000, replace=False)
            Z_subset = Z_test[indices]
            y_subset = y_test[indices]
        else:
            Z_subset = Z_test
            y_subset = y_test

        logger.info(f"Calcolo su {len(Z_subset)} campioni con {n_repeats} ripetizioni...")

        # Calcola permutation importance
        perm_result = permutation_importance(
            self.rf_model,
            Z_subset,
            y_subset,
            n_repeats=n_repeats,
            random_state=42,
            scoring='accuracy',
            n_jobs=-1
        )

        # Crea DataFrame risultati
        importance_df = pd.DataFrame({
            'Latent_Dimension': [f'Latent_Dim_{i}' for i in range(len(perm_result.importances_mean))],
            'Permutation_Importance': perm_result.importances_mean,
            'Permutation_Std': perm_result.importances_std,
            'Permutation_Min': perm_result.importances.min(axis=1),
            'Permutation_Max': perm_result.importances.max(axis=1)
        })

        # Ordina per importance
        importance_df = importance_df.sort_values('Permutation_Importance', ascending=False).reset_index(drop=True)
        importance_df['Ranking'] = range(1, len(importance_df) + 1)

        # Calcola percentuali (solo per valori positivi)
        positive_imp = importance_df[importance_df['Permutation_Importance'] > 0]['Permutation_Importance']
        total_positive = positive_imp.sum()

        importance_df['Percentuale'] = 0.0
        importance_df.loc[importance_df['Permutation_Importance'] > 0, 'Percentuale'] = \
            (importance_df.loc[importance_df[
                                   'Permutation_Importance'] > 0, 'Permutation_Importance'] / total_positive * 100) if total_positive > 0 else 0

        importance_df['Percentuale_Cumulativa'] = importance_df['Percentuale'].cumsum()

        # Categorizza importance
        scores = importance_df['Permutation_Importance']
        importance_df['Significativita'] = 'NON_SIGNIFICATIVA'
        importance_df.loc[scores > 0, 'Significativita'] = 'BASSA'
        if len(scores[scores > 0]) > 0:
            importance_df.loc[scores > np.percentile(scores[scores > 0], 70), 'Significativita'] = 'MEDIA'
            importance_df.loc[scores > np.percentile(scores[scores > 0], 90), 'Significativita'] = 'ALTA'

        logger.info(f"Top 5 dimensioni latenti - Permutation:")
        for i, row in importance_df.head(5).iterrows():
            logger.info(
                f"  {row['Latent_Dimension']}: {row['Permutation_Importance']:.4f} ± {row['Permutation_Std']:.4f}")

        return importance_df

    def get_encoder_weights(self):
        """Estrae pesi combinati encoder"""
        linear_layers = [m for m in self.sae_model.encoder if isinstance(m, nn.Linear)]

        W_combined = linear_layers[0].weight.data.cpu().numpy().T
        for layer in linear_layers[1:]:
            W = layer.weight.data.cpu().numpy().T
            W_combined = np.dot(W_combined, W)

        logger.info(f"Pesi encoder estratti: {W_combined.shape}")
        return W_combined

    def map_to_bacteria(self, latent_importance_df, W_encoder, bacterial_features):
        """Mappa importance latenti ai batteri"""
        logger.info("Mapping permutation importance ai batteri...")

        i_latent = latent_importance_df['Permutation_Importance'].values

        # Verifica dimensioni
        if W_encoder.shape[1] != len(i_latent):
            W_encoder = W_encoder[:, :len(i_latent)]

        # Calcola importance per ogni batterio (solo valori positivi)
        i_latent_positive = np.maximum(i_latent, 0)  # Considera solo importance positive
        bacterial_importance = np.abs(W_encoder) @ i_latent_positive

        # Crea DataFrame risultati
        results_df = pd.DataFrame({
            'Batterio': bacterial_features,
            'Permutation_Mapped_Importance': bacterial_importance
        })

        results_df = results_df.sort_values('Permutation_Mapped_Importance', ascending=False).reset_index(drop=True)
        results_df['Ranking'] = range(1, len(results_df) + 1)

        total = results_df['Permutation_Mapped_Importance'].sum()
        results_df['Percentuale'] = (results_df['Permutation_Mapped_Importance'] / total * 100) if total > 0 else 0
        results_df['Percentuale_Cumulativa'] = results_df['Percentuale'].cumsum()

        # Categorizzazione
        scores = results_df['Permutation_Mapped_Importance']
        if scores.max() > 0:
            t_high, t_med = np.percentile(scores[scores > 0], 90), np.percentile(scores[scores > 0], 70)
            results_df['Livello_Importanza'] = pd.cut(scores, bins=[-np.inf, t_med, t_high, np.inf],
                                                      labels=['BASSA', 'MEDIA', 'ALTA'])
        else:
            results_df['Livello_Importanza'] = 'BASSA'

        logger.info(f"Top 10 batteri - Permutation Mapped:")
        for i, row in results_df.head(10).iterrows():
            logger.info(f"  {i + 1}. {row['Batterio'][:50]}: {row['Permutation_Mapped_Importance']:.4f}")

        return results_df

    def visualize_permutation_results(self, latent_df, bacterial_df):
        """Visualizza risultati Permutation"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Top latenti con error bars
        top_latent = latent_df.head(15)
        x_pos = range(len(top_latent))
        axes[0, 0].bar(x_pos, top_latent['Permutation_Importance'],
                       yerr=top_latent['Permutation_Std'], capsize=5, alpha=0.7)
        axes[0, 0].set_title('Top 15 Dimensioni Latenti - Permutation Importance')
        axes[0, 0].set_xlabel('Dimensioni Latenti')
        axes[0, 0].set_ylabel('Permutation Importance')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels([f'L{i}' for i in range(len(top_latent))], rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)

        # Plot 2: Distribuzione con significatività
        sig_colors = {'ALTA': 'red', 'MEDIA': 'orange', 'BASSA': 'yellow', 'NON_SIGNIFICATIVA': 'lightgray'}
        for sig_level in ['ALTA', 'MEDIA', 'BASSA', 'NON_SIGNIFICATIVA']:
            subset = latent_df[latent_df['Significativita'] == sig_level]
            if len(subset) > 0:
                axes[0, 1].hist(subset['Permutation_Importance'], bins=15, alpha=0.6,
                                label=sig_level, color=sig_colors[sig_level], edgecolor='black')

        axes[0, 1].set_title('Distribuzione Permutation Importance - Latenti')
        axes[0, 1].set_xlabel('Permutation Importance')
        axes[0, 1].set_ylabel('Frequenza')
        axes[0, 1].legend()
        axes[0, 1].axvline(0, color='black', linestyle='--', alpha=0.5)

        # Plot 3: Top batteri
        top_bacteria = bacterial_df.head(15)
        bacteria_labels = [name[:20] + '...' if len(name) > 20 else name for name in top_bacteria['Batterio']]
        axes[1, 0].bar(range(len(top_bacteria)), top_bacteria['Permutation_Mapped_Importance'])
        axes[1, 0].set_title('Top 15 Batteri - Permutation Mapped Importance')
        axes[1, 0].set_xlabel('Specie Batteriche')
        axes[1, 0].set_ylabel('Mapped Importance')
        axes[1, 0].set_xticks(range(len(top_bacteria)))
        axes[1, 0].set_xticklabels(bacteria_labels, rotation=45, ha='right')
        axes[1, 0].grid(axis='y', alpha=0.3)

        # Plot 4: Confronto Importance vs Std
        axes[1, 1].scatter(latent_df['Permutation_Importance'], latent_df['Permutation_Std'],
                           alpha=0.6, c=latent_df['Ranking'], cmap='viridis_r')
        axes[1, 1].set_xlabel('Permutation Importance')
        axes[1, 1].set_ylabel('Standard Deviation')
        axes[1, 1].set_title('Importance vs Variabilità')
        axes[1, 1].grid(alpha=0.3)

        # Aggiungi colorbar
        scatter = axes[1, 1].scatter(latent_df['Permutation_Importance'], latent_df['Permutation_Std'],
                                     c=latent_df['Ranking'], cmap='viridis_r', alpha=0)
        cbar = plt.colorbar(scatter, ax=axes[1, 1])
        cbar.set_label('Ranking')

        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'sae_permutation_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Plot salvato: {plot_path}")
        return plot_path

    def save_results(self, latent_df, bacterial_df, performance=None):
        """Salva tutti i risultati"""
        # CSV latenti
        latent_path = os.path.join(self.output_dir, 'sae_latent_permutation_importance.csv')
        latent_df.to_csv(latent_path, index=False)

        # CSV batteri
        bacterial_path = os.path.join(self.output_dir, 'sae_bacterial_permutation_importance.csv')
        bacterial_df.to_csv(bacterial_path, index=False)

        # Performance se disponibile
        if performance:
            perf_df = pd.DataFrame([
                {'Metrica': 'Accuracy', 'Valore': performance.get('accuracy', np.nan)},
                {'Metrica': 'Precision_Cancer', 'Valore': performance.get('precision_cancer', np.nan)},
                {'Metrica': 'Recall_Cancer', 'Valore': performance.get('recall_cancer', np.nan)},
                {'Metrica': 'F1_Cancer', 'Valore': performance.get('f1_cancer', np.nan)}
            ])
            perf_path = os.path.join(self.output_dir, 'sae_permutation_performance.csv')
            perf_df.to_csv(perf_path, index=False)

        logger.info(f"Risultati salvati in: {self.output_dir}")
        return {
            'latent_importance': latent_path,
            'bacterial_importance': bacterial_path,
            'performance': perf_path if performance else None
        }


def run_sae_permutation_analysis(csv_path, sae_path, rf_path, output_dir='./results_sae_permutation'):
    """Esegue analisi Permutation completa per SAE+RF"""
    print("=" * 60)
    print("SAE + RF - ANALISI PERMUTATION IMPORTANCE")
    print("=" * 60)

    explainer = SAEPermutationExplainer(sae_path, rf_path, output_dir)

    # 1. Carica dati
    X, y, bacterial_features = explainer.load_microbiome_dataset(csv_path)

    # 2. Carica modelli
    explainer.load_models()

    # 3. Estrai latenti
    Z = explainer.encode_latent(X)

    # 4. Valutazione performance
    X_train, X_test, y_train, y_test = train_test_split(Z, y, test_size=0.2, stratify=y, random_state=42)
    y_pred = explainer.rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Normal', 'Cancer'], output_dict=True)

    performance = {
        'accuracy': acc,
        'precision_cancer': report['Cancer']['precision'],
        'recall_cancer': report['Cancer']['recall'],
        'f1_cancer': report['Cancer']['f1-score']
    }

    # 5. Permutation importance latenti
    latent_importance = explainer.calculate_permutation_importance(Z, y, n_repeats=10)

    # 6. Mapping ai batteri
    W_encoder = explainer.get_encoder_weights()
    bacterial_importance = explainer.map_to_bacteria(latent_importance, W_encoder, bacterial_features)

    # 7. Visualizzazione
    plot_path = explainer.visualize_permutation_results(latent_importance, bacterial_importance)

    # 8. Salvataggio
    file_paths = explainer.save_results(latent_importance, bacterial_importance, performance)

    # Risultati
    print("\nRISULTATI PERMUTATION IMPORTANCE - SAE+RF:")
    print(f"Accuracy: {performance['accuracy']:.3f}")
    print(f"F1-Score Cancer: {performance['f1_cancer']:.3f}")

    positive_latents = len(latent_importance[latent_importance['Permutation_Importance'] > 0])
    total_latents = len(latent_importance)
    print(f"Dimensioni significative: {positive_latents}/{total_latents}")

    print("\nTOP 10 BATTERI (Permutation Mapped):")
    for i, row in bacterial_importance.head(10).iterrows():
        print(f"{i + 1:2d}. {row['Batterio'][:45]:<45} | {row['Permutation_Mapped_Importance']:.4f}")

    return {
        'latent_importance': latent_importance,
        'bacterial_importance': bacterial_importance,
        'performance': performance,
        'files': file_paths,
        'plot': plot_path
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='SAE+RF Permutation Importance Analysis')
    parser.add_argument('--csv', default="df_cancro_colon_normalizzato.csv")
    parser.add_argument('--sae', default="../results/OptimizedSAE/optimized_sae_fold5.pt")
    parser.add_argument('--rf', default="../results/OptimizedSAE/optimized_rf_fold5.pkl")
    parser.add_argument('--out', default='./results_sae_permutation')

    args = parser.parse_args()

    try:
        results = run_sae_permutation_analysis(args.csv, args.sae, args.rf, args.out)
        print("\n Analisi Permutation SAE+RF completata!")
    except Exception as e:
        print(f"\n Errore: {e}")
        import traceback

        traceback.print_exc()