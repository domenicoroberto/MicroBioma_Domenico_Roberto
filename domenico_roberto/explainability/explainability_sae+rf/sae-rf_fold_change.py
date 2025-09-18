"""
SAE + Random Forest - Modulo Fold Change
Calcola Fold Change sui dati originali per identificare batteri discriminanti
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SAEFoldChangeExplainer:
    def __init__(self, output_dir='./results_sae_foldchange'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        logger.info(f"SAE Fold Change Explainer initialized - Output: {self.output_dir}")

    def load_microbiome_dataset(self, csv_path):
        """Carica dataset mantenendo i dati originali per Fold Change"""
        logger.info(f"Caricamento dataset da: {csv_path}")
        df = pd.read_csv(csv_path)

        metadata_cols = [
            'SampleID', 'SubjectID', 'Diagnosis', 'Study', 'Country',
            'Age', 'Gender', 'BMI', 'Total_reads', 'Reads_after_QC',
            'used_read_count_percentage', '16S_Region', 'Seq_platform'
        ]

        bacterial_features = [c for c in df.columns if c not in metadata_cols]
        df_bin = df[df['Diagnosis'].isin(['Normal', 'Cancer'])].copy()

        # Per Fold Change usiamo i dati ORIGINALI (non il preprocessing del SAE)
        X_original = df_bin[bacterial_features].values.astype(np.float32)
        y = df_bin['Diagnosis'].map({'Normal': 0, 'Cancer': 1}).values

        if np.isnan(X_original).any():
            X_original = np.nan_to_num(X_original, nan=0.0)

        logger.info(f"Dataset originale preparato: {X_original.shape} - {len(bacterial_features)} features")
        logger.info(f"Normal: {np.sum(y == 0)}, Cancer: {np.sum(y == 1)}")

        return X_original, y, bacterial_features

    def calculate_fold_change(self, X, y, bacterial_features,
                              min_abundance_threshold=1e-6,
                              pseudocount=1e-8):
        """
        Calcola Fold Change tra Normal e Cancer per ogni batterio

        Args:
            X: Dati originali
            y: Labels (0=Normal, 1=Cancer)
            bacterial_features: Nomi batteri
            min_abundance_threshold: Soglia minima abbondanza
            pseudocount: Pseudocount per evitare divisione per zero
        """
        logger.info("Calcolo Fold Change sui dati originali...")

        # Separa campioni per classe
        normal_mask = (y == 0)
        cancer_mask = (y == 1)

        X_normal = X[normal_mask]
        X_cancer = X[cancer_mask]

        logger.info(f"Campioni Normal: {X_normal.shape[0]}")
        logger.info(f"Campioni Cancer: {X_cancer.shape[0]}")

        # Calcola medie per classe
        mean_normal = np.mean(X_normal, axis=0)
        mean_cancer = np.mean(X_cancer, axis=0)

        # Calcola deviazioni standard
        std_normal = np.std(X_normal, axis=0)
        std_cancer = np.std(X_cancer, axis=0)

        # Fold Change = Cancer_mean / Normal_mean
        # Aggiungi pseudocount per evitare divisione per zero
        fold_change = (mean_cancer + pseudocount) / (mean_normal + pseudocount)

        # Log2 Fold Change
        log2_fold_change = np.log2(fold_change)

        # Test statistico (Mann-Whitney U test) per significatività
        p_values = []
        for i in range(X.shape[1]):
            try:
                _, p_val = stats.mannwhitneyu(X_normal[:, i], X_cancer[:, i], alternative='two-sided')
                p_values.append(p_val)
            except ValueError:
                # Se tutti i valori sono uguali
                p_values.append(1.0)

        p_values = np.array(p_values)

        # Correzione per multiple testing (Benjamini-Hochberg)
        from statsmodels.stats.multitest import multipletests
        _, p_values_corrected, _, _ = multipletests(p_values, method='fdr_bh')

        # Crea DataFrame risultati
        results_df = pd.DataFrame({
            'Batterio': bacterial_features,
            'Mean_Normal': mean_normal,
            'Mean_Cancer': mean_cancer,
            'Std_Normal': std_normal,
            'Std_Cancer': std_cancer,
            'Fold_Change': fold_change,
            'Log2_Fold_Change': log2_fold_change,
            'P_Value': p_values,
            'P_Value_Corrected': p_values_corrected
        })

        # Calcola Absolute Log2 Fold Change per ranking
        results_df['Abs_Log2_FC'] = np.abs(results_df['Log2_Fold_Change'])

        # Ordina per Absolute Log2 Fold Change
        results_df = results_df.sort_values('Abs_Log2_FC', ascending=False).reset_index(drop=True)
        results_df['Ranking'] = range(1, len(results_df) + 1)

        # Categorizza significatività
        results_df['Significativita_Statistica'] = 'NON_SIGNIFICATIVA'
        results_df.loc[results_df['P_Value_Corrected'] < 0.05, 'Significativita_Statistica'] = 'SIGNIFICATIVA'
        results_df.loc[results_df['P_Value_Corrected'] < 0.01, 'Significativita_Statistica'] = 'ALTAMENTE_SIGNIFICATIVA'

        # Categorizza direzione cambiamento
        results_df['Direzione'] = 'NEUTRO'
        results_df.loc[results_df['Log2_Fold_Change'] > 1, 'Direzione'] = 'UP_REGULATED_CANCER'
        results_df.loc[results_df['Log2_Fold_Change'] < -1, 'Direzione'] = 'DOWN_REGULATED_CANCER'

        # Categorizza magnitude
        abs_fc = results_df['Abs_Log2_FC']
        results_df['Magnitude_Cambiamento'] = 'BASSO'
        results_df.loc[abs_fc > np.percentile(abs_fc, 70), 'Magnitude_Cambiamento'] = 'MEDIO'
        results_df.loc[abs_fc > np.percentile(abs_fc, 90), 'Magnitude_Cambiamento'] = 'ALTO'

        # Statistiche riassuntive
        sig_count = np.sum(results_df['P_Value_Corrected'] < 0.05)
        up_reg = np.sum(results_df['Log2_Fold_Change'] > 1)
        down_reg = np.sum(results_df['Log2_Fold_Change'] < -1)

        logger.info(f"Fold Change Statistics:")
        logger.info(f"  - Batteri significativi (p<0.05): {sig_count}/{len(results_df)}")
        logger.info(f"  - Up-regulated in Cancer: {up_reg}")
        logger.info(f"  - Down-regulated in Cancer: {down_reg}")
        logger.info(
            f"  - Range Log2FC: [{results_df['Log2_Fold_Change'].min():.2f}, {results_df['Log2_Fold_Change'].max():.2f}]")

        return results_df

    def analyze_top_fold_change_bacteria(self, fold_change_df, top_k=15):
        """Analizza i batteri con maggior fold change"""
        logger.info(f"Analisi top {top_k} batteri per Fold Change...")

        top_bacteria = fold_change_df.head(top_k).copy()

        # Statistiche sui top batteri
        sig_in_top = np.sum(top_bacteria['Significativita_Statistica'] != 'NON_SIGNIFICATIVA')
        up_in_top = np.sum(top_bacteria['Direzione'] == 'UP_REGULATED_CANCER')
        down_in_top = np.sum(top_bacteria['Direzione'] == 'DOWN_REGULATED_CANCER')

        logger.info(f"Top {top_k} batteri:")
        logger.info(f"  - Significativi: {sig_in_top}/{top_k}")
        logger.info(f"  - Up-regulated: {up_in_top}")
        logger.info(f"  - Down-regulated: {down_in_top}")

        return top_bacteria

    def visualize_fold_change_results(self, fold_change_df, top_analysis_df):
        """Visualizza risultati Fold Change"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))

        # Plot 1: Volcano Plot
        ax1 = axes[0, 0]
        x = fold_change_df['Log2_Fold_Change']
        y = -np.log10(fold_change_df['P_Value_Corrected'])

        # Colora per significatività
        colors = []
        for _, row in fold_change_df.iterrows():
            if row['P_Value_Corrected'] < 0.01 and abs(row['Log2_Fold_Change']) > 1:
                colors.append('red')  # Altamente significativo
            elif row['P_Value_Corrected'] < 0.05 and abs(row['Log2_Fold_Change']) > 0.5:
                colors.append('orange')  # Significativo
            else:
                colors.append('lightgray')  # Non significativo

        ax1.scatter(x, y, c=colors, alpha=0.6, s=20)
        ax1.axhline(-np.log10(0.05), color='blue', linestyle='--', alpha=0.7, label='p=0.05')
        ax1.axhline(-np.log10(0.01), color='red', linestyle='--', alpha=0.7, label='p=0.01')
        ax1.axvline(1, color='green', linestyle='--', alpha=0.7, label='FC=2')
        ax1.axvline(-1, color='green', linestyle='--', alpha=0.7)
        ax1.set_xlabel('Log2 Fold Change')
        ax1.set_ylabel('-Log10 P-value')
        ax1.set_title('Volcano Plot: Fold Change vs Significatività')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Plot 2: Top batteri absolute fold change
        ax2 = axes[0, 1]
        top_15 = top_analysis_df.head(15)
        bacteria_names = [name[:20] + '...' if len(name) > 20 else name for name in top_15['Batterio']]
        colors_fc = ['red' if fc > 0 else 'blue' for fc in top_15['Log2_Fold_Change']]

        bars = ax2.bar(range(len(top_15)), top_15['Abs_Log2_FC'], color=colors_fc, alpha=0.7)
        ax2.set_title('Top 15 Batteri - Absolute Log2 Fold Change')
        ax2.set_xlabel('Specie Batteriche')
        ax2.set_ylabel('Absolute Log2 Fold Change')
        ax2.set_xticks(range(len(top_15)))
        ax2.set_xticklabels(bacteria_names, rotation=45, ha='right')
        ax2.grid(axis='y', alpha=0.3)

        # Plot 3: Distribuzione Fold Change
        ax3 = axes[0, 2]
        ax3.hist(fold_change_df['Log2_Fold_Change'], bins=50, alpha=0.7, edgecolor='black')
        ax3.axvline(0, color='red', linestyle='--', alpha=0.7, label='No Change')
        ax3.axvline(1, color='green', linestyle='--', alpha=0.7, label='2-fold up')
        ax3.axvline(-1, color='green', linestyle='--', alpha=0.7, label='2-fold down')
        ax3.set_xlabel('Log2 Fold Change')
        ax3.set_ylabel('Frequenza')
        ax3.set_title('Distribuzione Log2 Fold Change')
        ax3.legend()
        ax3.grid(alpha=0.3)

        # Plot 4: Significatività vs Magnitude
        ax4 = axes[1, 0]
        sig_data = fold_change_df.groupby(['Significativita_Statistica', 'Magnitude_Cambiamento']).size().unstack(
            fill_value=0)
        sig_data.plot(kind='bar', ax=ax4, stacked=True)
        ax4.set_title('Significatività vs Magnitude del Cambiamento')
        ax4.set_xlabel('Significatività Statistica')
        ax4.set_ylabel('Numero Batteri')
        ax4.tick_params(axis='x', rotation=45)
        ax4.legend(title='Magnitude')

        # Plot 5: Up vs Down regulation
        ax5 = axes[1, 1]
        direction_counts = fold_change_df['Direzione'].value_counts()
        colors_pie = {'UP_REGULATED_CANCER': 'red', 'DOWN_REGULATED_CANCER': 'blue', 'NEUTRO': 'gray'}
        pie_colors = [colors_pie.get(dir_name, 'gray') for dir_name in direction_counts.index]

        ax5.pie(direction_counts.values, labels=direction_counts.index, autopct='%1.1f%%', colors=pie_colors)
        ax5.set_title('Direzione Regolazione nei Tumori')

        # Plot 6: Mean abundance comparison (top 10)
        ax6 = axes[1, 2]
        top_10 = top_analysis_df.head(10)
        x_pos = np.arange(len(top_10))
        width = 0.35

        ax6.bar(x_pos - width / 2, top_10['Mean_Normal'], width, label='Normal', alpha=0.7, color='blue')
        ax6.bar(x_pos + width / 2, top_10['Mean_Cancer'], width, label='Cancer', alpha=0.7, color='red')

        ax6.set_title('Abbondanza Media: Normal vs Cancer (Top 10)')
        ax6.set_xlabel('Specie Batteriche')
        ax6.set_ylabel('Abbondanza Media')
        ax6.set_xticks(x_pos)
        bacteria_labels_short = [name[:15] + '...' if len(name) > 15 else name for name in top_10['Batterio']]
        ax6.set_xticklabels(bacteria_labels_short, rotation=45, ha='right')
        ax6.legend()
        ax6.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'sae_foldchange_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Plot salvato: {plot_path}")
        return plot_path

    def save_results(self, fold_change_df, top_analysis_df):
        """Salva tutti i risultati Fold Change"""

        # CSV completo fold change
        full_path = os.path.join(self.output_dir, 'sae_fold_change_completo.csv')
        fold_change_df.to_csv(full_path, index=False)

        # CSV top batteri
        top_path = os.path.join(self.output_dir, 'sae_top_fold_change.csv')
        top_analysis_df.to_csv(top_path, index=False)

        # Statistiche riassuntive
        stats_data = {
            'Metrica': [
                'Totale_Batteri',
                'Significativi_p005',
                'Significativi_p001',
                'Up_Regulated_Cancer',
                'Down_Regulated_Cancer',
                'Neutri',
                'Max_Log2FC',
                'Min_Log2FC',
                'Media_AbsLog2FC'
            ],
            'Valore': [
                len(fold_change_df),
                np.sum(fold_change_df['P_Value_Corrected'] < 0.05),
                np.sum(fold_change_df['P_Value_Corrected'] < 0.01),
                np.sum(fold_change_df['Direzione'] == 'UP_REGULATED_CANCER'),
                np.sum(fold_change_df['Direzione'] == 'DOWN_REGULATED_CANCER'),
                np.sum(fold_change_df['Direzione'] == 'NEUTRO'),
                fold_change_df['Log2_Fold_Change'].max(),
                fold_change_df['Log2_Fold_Change'].min(),
                fold_change_df['Abs_Log2_FC'].mean()
            ]
        }

        stats_df = pd.DataFrame(stats_data)
        stats_path = os.path.join(self.output_dir, 'sae_fold_change_statistics.csv')
        stats_df.to_csv(stats_path, index=False)

        logger.info(f"Risultati salvati in: {self.output_dir}")
        return {
            'full_results': full_path,
            'top_bacteria': top_path,
            'statistics': stats_path
        }


def run_sae_fold_change_analysis(csv_path, output_dir='./results_sae_foldchange'):
    """Esegue analisi Fold Change completa per SAE (sui dati originali)"""
    print("=" * 60)
    print("SAE + RF - ANALISI FOLD CHANGE")
    print("=" * 60)

    explainer = SAEFoldChangeExplainer(output_dir)

    # 1. Carica dati originali (senza preprocessing SAE)
    X, y, bacterial_features = explainer.load_microbiome_dataset(csv_path)

    # 2. Calcola Fold Change
    fold_change_results = explainer.calculate_fold_change(X, y, bacterial_features)

    # 3. Analizza top batteri
    top_bacteria = explainer.analyze_top_fold_change_bacteria(fold_change_results, top_k=20)

    # 4. Visualizzazione
    plot_path = explainer.visualize_fold_change_results(fold_change_results, top_bacteria)

    # 5. Salvataggio
    file_paths = explainer.save_results(fold_change_results, top_bacteria)

    # Risultati riassuntivi
    sig_count = np.sum(fold_change_results['P_Value_Corrected'] < 0.05)
    highly_sig_count = np.sum(fold_change_results['P_Value_Corrected'] < 0.01)
    up_reg = np.sum(fold_change_results['Direzione'] == 'UP_REGULATED_CANCER')
    down_reg = np.sum(fold_change_results['Direzione'] == 'DOWN_REGULATED_CANCER')

    print("\nRISULTATI FOLD CHANGE ANALYSIS - SAE:")
    print(f"Batteri totali analizzati: {len(fold_change_results)}")
    print(f"Significativi (p<0.05): {sig_count}")
    print(f"Altamente significativi (p<0.01): {highly_sig_count}")
    print(f"Up-regulated in Cancer: {up_reg}")
    print(f"Down-regulated in Cancer: {down_reg}")

    print("\nTOP 10 BATTERI (Absolute Log2 Fold Change):")
    for i, row in top_bacteria.head(10).iterrows():
        direction = "↑" if row['Log2_Fold_Change'] > 0 else "↓"
        sig_marker = "***" if row['P_Value_Corrected'] < 0.001 else "**" if row['P_Value_Corrected'] < 0.01 else "*" if \
        row['P_Value_Corrected'] < 0.05 else ""
        print(f"{i + 1:2d}. {row['Batterio'][:40]:<40} | {direction} {row['Abs_Log2_FC']:.3f} {sig_marker}")

    return {
        'fold_change_results': fold_change_results,
        'top_bacteria': top_bacteria,
        'files': file_paths,
        'plot': plot_path
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='SAE+RF Fold Change Analysis')
    parser.add_argument('--csv', default="df_cancro_colon_normalizzato.csv")
    parser.add_argument('--out', default='./results_sae_foldchange')

    args = parser.parse_args()

    try:
        results = run_sae_fold_change_analysis(args.csv, args.out)
        print("\n✅ Analisi Fold Change SAE completata!")
    except Exception as e:
        print(f"\n❌ Errore: {e}")
        import traceback

        traceback.print_exc()