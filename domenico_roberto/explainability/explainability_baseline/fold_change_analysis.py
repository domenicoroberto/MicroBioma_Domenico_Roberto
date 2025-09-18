"""
Explainability per Microbioma - Modello Baseline: Fold Change Analysis
Analisi delle differenze biologiche reali tra pazienti Normal vs Cancer
Indipendente dal modello ML - focus su biomarcatori biologici
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split
import logging
import os
import warnings

warnings.filterwarnings('ignore')

# Configurazione logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FoldChangeAnalyzer:
    """
    Analizzatore per Fold Change Analysis del microbioma
    Focus su differenze biologiche reali tra pazienti Normal vs Cancer
    """

    def __init__(self, output_dir="./results_fold_change_analysis"):
        """
        Inizializza l'analizzatore Fold Change

        Args:
            output_dir: Directory per salvare risultati
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Inizializzato FoldChangeAnalyzer - Output: {output_dir}")

    def load_microbiome_dataset(self, csv_path):
        """
        Carica il dataset del microbioma per analisi biologica

        Args:
            csv_path: Percorso al file CSV normalizzato

        Returns:
            tuple: (X_data, y_data, feature_names)
        """
        logger.info(f"Caricamento dataset da: {csv_path}")

        # Carica dataset
        df = pd.read_csv(csv_path)
        logger.info(f"Dataset caricato: {df.shape[0]} campioni, {df.shape[1]} colonne")

        # Identifica colonne metadata da escludere
        metadata_cols = [
            'SampleID', 'SubjectID', 'Diagnosis', 'Study', 'Country',
            'Age', 'Gender', 'BMI', 'Total_reads', 'Reads_after_QC',
            'used_read_count_percentage', '16S_Region', 'Seq_platform'
        ]

        # Features batteriche = tutte le altre colonne
        bacterial_features = [col for col in df.columns if col not in metadata_cols]
        logger.info(f"Identificate {len(bacterial_features)} specie batteriche")

        # Filtra per classificazione binaria Normal vs Cancer
        df_binary = df[df['Diagnosis'].isin(['Normal', 'Cancer'])].copy()

        # Verifica distribuzione
        diagnosis_counts = df_binary['Diagnosis'].value_counts()
        logger.info(f"Classificazione binaria: {diagnosis_counts.to_dict()}")

        # Estrai features (470 specie batteriche)
        X_data = df_binary[bacterial_features].values

        # Mantieni anche le etichette testuali per l'analisi
        y_labels = df_binary['Diagnosis'].values

        # Target binario: Normal=0, Cancer=1
        target_mapping = {'Normal': 0, 'Cancer': 1}
        y_data = df_binary['Diagnosis'].map(target_mapping).values

        # Gestisci valori mancanti
        if np.isnan(X_data).any():
            logger.warning("Gestione valori mancanti: sostituzione con 0")
            X_data = np.nan_to_num(X_data, nan=0.0)

        logger.info(f"Dataset preparato per analisi biologica:")
        logger.info(f"  - Shape: {X_data.shape}")
        logger.info(f"  - Normal (sani): {np.sum(y_data == 0)} campioni")
        logger.info(f"  - Cancer (malati): {np.sum(y_data == 1)} campioni")

        return X_data, y_data, y_labels, bacterial_features

    def calculate_fold_change_analysis(self, X_data, y_data, feature_names):
        """
        Calcola Fold Change Analysis completa per tutti i batteri

        Args:
            X_data: Matrice features (campioni x batteri)
            y_data: Array target (0=Normal, 1=Cancer)
            feature_names: Lista nomi delle specie batteriche

        Returns:
            pandas.DataFrame: Risultati Fold Change con statistiche
        """
        logger.info("Calcolo Fold Change Analysis per differenze biologiche...")
        logger.info("Analizzando differenze tra pazienti Normal vs Cancer...")

        # Separa i dati per gruppo
        normal_mask = (y_data == 0)
        cancer_mask = (y_data == 1)

        normal_data = X_data[normal_mask]
        cancer_data = X_data[cancer_mask]

        logger.info(f"Gruppi separati: Normal={normal_data.shape[0]}, Cancer={cancer_data.shape[0]}")

        # Lista per raccogliere risultati
        fold_change_results = []

        for i, bacterium in enumerate(feature_names):
            # Valori del batterio per ogni gruppo
            normal_values = normal_data[:, i]
            cancer_values = cancer_data[:, i]

            # Statistiche descrittive
            normal_mean = np.mean(normal_values)
            cancer_mean = np.mean(cancer_values)
            normal_std = np.std(normal_values)
            cancer_std = np.std(cancer_values)
            normal_median = np.median(normal_values)
            cancer_median = np.median(cancer_values)

            # Calcola Fold Change (con protezione divisione per zero)
            MIN_THRESHOLD = 1e-6

            if normal_mean > MIN_THRESHOLD:
                fold_change = cancer_mean / normal_mean
            elif cancer_mean > MIN_THRESHOLD:
                # Se normal è quasi zero ma cancer è positivo
                fold_change = cancer_mean / MIN_THRESHOLD  # Valore molto alto ma finito
            else:
                # Se entrambi sono quasi zero
                fold_change = 1.0

            # VERIFICA
            if fold_change < 0:
                print(f"ERRORE: FC negativo per {bacterium}")

            # Log2 Fold Change (più comune in biologia)
            if fold_change > 0:
                log2_fold_change = np.log2(fold_change)
            else:
                log2_fold_change = np.nan

            # Test statistici per significatività
            # T-test di Welch (non assume varianze uguali)
            try:
                t_stat, t_pvalue = stats.ttest_ind(cancer_values, normal_values, equal_var=False)
            except:
                t_stat, t_pvalue = np.nan, 1.0

            # Mann-Whitney U test (non-parametrico)
            try:
                u_stat, u_pvalue = mannwhitneyu(cancer_values, normal_values, alternative='two-sided')
            except:
                u_stat, u_pvalue = np.nan, 1.0

            # Effect size (Cohen's d)
            pooled_std = np.sqrt(
                ((len(normal_values) - 1) * normal_std ** 2 + (len(cancer_values) - 1) * cancer_std ** 2) /
                (len(normal_values) + len(cancer_values) - 2))
            if pooled_std > 0:
                cohens_d = (cancer_mean - normal_mean) / pooled_std
            else:
                cohens_d = 0

            # Categorizzazione biologica
            biological_role = self._categorize_biological_role(fold_change, t_pvalue)

            # Magnitude del cambiamento
            change_magnitude = self._assess_change_magnitude(fold_change)

            # Direzione del cambiamento
            change_direction = self._determine_change_direction(fold_change)

            fold_change_results.append({
                'Batterio': bacterium,
                'Fold_Change': fold_change,
                'Log2_Fold_Change': log2_fold_change,
                'Normal_Mean': normal_mean,
                'Cancer_Mean': cancer_mean,
                'Normal_Std': normal_std,
                'Cancer_Std': cancer_std,
                'Normal_Median': normal_median,
                'Cancer_Median': cancer_median,
                'T_Test_Statistic': t_stat,
                'T_Test_P_Value': t_pvalue,
                'Mann_Whitney_P_Value': u_pvalue,
                'Cohens_D': cohens_d,
                'Biological_Role': biological_role,
                'Change_Magnitude': change_magnitude,
                'Change_Direction': change_direction,
                'Statistically_Significant': t_pvalue < 0.05
            })

        # Crea DataFrame
        fc_df = pd.DataFrame(fold_change_results)

        # Ordina per Fold Change decrescente
        fc_df = fc_df.sort_values('Fold_Change', ascending=False)
        fc_df.reset_index(drop=True, inplace=True)

        # Aggiungi ranking
        fc_df['Ranking_FC'] = range(1, len(fc_df) + 1)

        # Correzione per multiple testing (Benjamini-Hochberg)
        from statsmodels.stats.multitest import multipletests

        valid_pvalues = fc_df['T_Test_P_Value'].dropna()
        if len(valid_pvalues) > 0:
            rejected, pvals_corrected, _, _ = multipletests(
                fc_df['T_Test_P_Value'].fillna(1.0),
                alpha=0.05,
                method='fdr_bh'
            )
            fc_df['T_Test_P_Value_Corrected'] = pvals_corrected
            fc_df['Significant_After_Correction'] = rejected
        else:
            fc_df['T_Test_P_Value_Corrected'] = 1.0
            fc_df['Significant_After_Correction'] = False

        # Statistiche riassuntive
        patogeni = len(fc_df[fc_df['Biological_Role'] == 'PATOGENO_CANDIDATO'])
        protettivi = len(fc_df[fc_df['Biological_Role'] == 'PROTETTIVO_CANDIDATO'])
        neutri = len(fc_df[fc_df['Biological_Role'] == 'NEUTRO'])
        significativi = len(fc_df[fc_df['Statistically_Significant'] == True])

        logger.info(f"Risultati Fold Change Analysis:")
        logger.info(f"  - Batteri patogeni candidati: {patogeni}")
        logger.info(f"  - Batteri protettivi candidati: {protettivi}")
        logger.info(f"  - Batteri neutri: {neutri}")
        logger.info(f"  - Statisticamente significativi: {significativi}")

        return fc_df

    def _categorize_biological_role(self, fold_change, p_value):
        """
        Categorizza il ruolo biologico del batterio
        """
        if p_value >= 0.05:
            return "NON_SIGNIFICATIVO"

        if fold_change > 1.5:
            return "PATOGENO_CANDIDATO"
        elif fold_change < 0.67:
            return "PROTETTIVO_CANDIDATO"
        else:
            return "NEUTRO"

    def _assess_change_magnitude(self, fold_change):
        """
        Valuta la magnitudo del cambiamento
        """
        if fold_change > 3.0 or fold_change < 0.33:
            return "DRASTICO"
        elif fold_change > 2.0 or fold_change < 0.5:
            return "ALTO"
        elif fold_change > 1.5 or fold_change < 0.67:
            return "MODERATO"
        else:
            return "BASSO"

    def _determine_change_direction(self, fold_change):
        """
        Determina la direzione del cambiamento
        """
        if fold_change > 1.0:
            return "AUMENTATO_IN_CANCER"
        elif fold_change < 1.0:
            return "DIMINUITO_IN_CANCER"
        else:
            return "INVARIATO"

    def identify_biomarker_candidates(self, fc_df, significance_threshold=0.05, fc_threshold=1.5):
        """
        Identifica candidati biomarcatori basati su criteri stringenti

        Args:
            fc_df: DataFrame con risultati Fold Change
            significance_threshold: Soglia p-value
            fc_threshold: Soglia Fold Change

        Returns:
            pandas.DataFrame: Candidati biomarcatori
        """
        logger.info("Identificazione candidati biomarcatori...")

        # Criteri per biomarcatori
        biomarker_criteria = (
                (fc_df['Statistically_Significant'] == True) &
                (fc_df['Significant_After_Correction'] == True) &
                ((fc_df['Fold_Change'] > fc_threshold) | (fc_df['Fold_Change'] < 1 / fc_threshold)) &
                (fc_df['Biological_Role'] != 'NON_SIGNIFICATIVO')
        )

        biomarkers = fc_df[biomarker_criteria].copy()

        # Ordina per significatività e magnitudo
        biomarkers['Priority_Score'] = (
                (1 - biomarkers['T_Test_P_Value_Corrected']) *
                np.abs(biomarkers['Log2_Fold_Change'])
        )

        biomarkers = biomarkers.sort_values('Priority_Score', ascending=False)
        biomarkers.reset_index(drop=True, inplace=True)

        # Aggiungi interpretazione
        biomarkers['Interpretazione_Clinica'] = biomarkers.apply(
            self._generate_clinical_interpretation, axis=1
        )

        logger.info(f"Candidati biomarcatori identificati: {len(biomarkers)}")

        if len(biomarkers) > 0:
            patogeni_bio = len(biomarkers[biomarkers['Biological_Role'] == 'PATOGENO_CANDIDATO'])
            protettivi_bio = len(biomarkers[biomarkers['Biological_Role'] == 'PROTETTIVO_CANDIDATO'])
            logger.info(f"  - Biomarcatori patogeni: {patogeni_bio}")
            logger.info(f"  - Biomarcatori protettivi: {protettivi_bio}")

        return biomarkers

    def _generate_clinical_interpretation(self, row):
        """
        Genera interpretazione clinica per un batterio biomarcatore
        """
        bacterium = row['Batterio']
        fc = row['Fold_Change']
        role = row['Biological_Role']
        magnitude = row['Change_Magnitude']

        if role == "PATOGENO_CANDIDATO":
            base = f"BIOMARCATORE PATOGENO: {bacterium} è {fc:.1f}x più abbondante nei pazienti con cancro"
            clinical = f" - Potenziale target terapeutico o marker diagnostico"
        elif role == "PROTETTIVO_CANDIDATO":
            base = f"BIOMARCATORE PROTETTIVO: {bacterium} è {fc:.1f}x meno abbondante nei pazienti con cancro"
            clinical = f" - Potenziale probiotico o marker di salute intestinale"
        else:
            base = f"BIOMARCATORE NEUTRO: {bacterium} (FC={fc:.1f})"
            clinical = f" - Significativo statisticamente ma ruolo biologico poco chiaro"

        magnitude_desc = f" (cambiamento {magnitude.lower()})"

        return base + magnitude_desc + clinical

    def visualize_fold_change_results(self, fc_df, biomarkers_df, save_plot=True):
        """
        Crea visualizzazioni per i risultati Fold Change Analysis

        Args:
            fc_df: DataFrame completo risultati
            biomarkers_df: DataFrame biomarcatori candidati
            save_plot: Se salvare il plot
        """
        logger.info("Creazione visualizzazioni Fold Change Analysis...")

        # Configura matplotlib backend
        import matplotlib
        matplotlib.use('Agg')

        # Crea figure con 4 subplot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))

        # Plot 1: Volcano plot (Log2FC vs -log10(p-value))
        fc_df_clean = fc_df.dropna(subset=['Log2_Fold_Change', 'T_Test_P_Value'])

        if len(fc_df_clean) > 0:
            x = fc_df_clean['Log2_Fold_Change']
            y = -np.log10(fc_df_clean['T_Test_P_Value'].clip(lower=1e-10))

            # Colori basati su significatività e fold change
            colors = []
            for _, row in fc_df_clean.iterrows():
                if row['Biological_Role'] == 'PATOGENO_CANDIDATO':
                    colors.append('red')
                elif row['Biological_Role'] == 'PROTETTIVO_CANDIDATO':
                    colors.append('blue')
                elif row['Statistically_Significant']:
                    colors.append('orange')
                else:
                    colors.append('gray')

            ax1.scatter(x, y, c=colors, alpha=0.6, s=50)
            ax1.axhline(y=-np.log10(0.05), color='black', linestyle='--', alpha=0.5)
            ax1.axvline(x=np.log2(1.5), color='black', linestyle='--', alpha=0.5)
            ax1.axvline(x=np.log2(0.67), color='black', linestyle='--', alpha=0.5)

            ax1.set_xlabel('Log2 Fold Change')
            ax1.set_ylabel('-Log10 P-Value')
            ax1.set_title('Volcano Plot: Fold Change vs Significatività')
            ax1.grid(alpha=0.3)

        # Plot 2: Distribuzione ruoli biologici
        role_counts = fc_df['Biological_Role'].value_counts()
        colors_pie = ['red', 'blue', 'gray', 'lightgray']

        wedges, texts, autotexts = ax2.pie(role_counts.values, labels=role_counts.index,
                                           autopct='%1.1f%%', colors=colors_pie[:len(role_counts)],
                                           startangle=90)
        ax2.set_title('Distribuzione Ruoli Biologici')

        # Plot 3: Top 15 batteri per Fold Change
        top_fc = fc_df.head(15)
        bacteria_names = [name[:20] + '...' if len(name) > 20 else name for name in top_fc['Batterio']]
        fold_changes = top_fc['Fold_Change']
        bar_colors = [self._get_role_color(role) for role in top_fc['Biological_Role']]

        bars = ax3.barh(range(len(bacteria_names)), fold_changes, color=bar_colors, alpha=0.8)
        ax3.set_yticks(range(len(bacteria_names)))
        ax3.set_yticklabels(bacteria_names)
        ax3.set_xlabel('Fold Change')
        ax3.set_title('Top 15 Batteri per Fold Change')
        ax3.axvline(x=1.0, color='black', linestyle='-', alpha=0.5)
        ax3.axvline(x=1.5, color='red', linestyle='--', alpha=0.5)
        ax3.axvline(x=0.67, color='blue', linestyle='--', alpha=0.5)
        ax3.grid(axis='x', alpha=0.3)

        # Inverti l'ordine per avere il più alto in cima
        ax3.invert_yaxis()

        # Plot 4: Biomarcatori candidati (se presenti)
        if len(biomarkers_df) > 0:
            bio_top = biomarkers_df.head(10)
            bio_names = [name[:15] + '...' if len(name) > 15 else name for name in bio_top['Batterio']]
            bio_scores = bio_top['Priority_Score']
            bio_colors = [self._get_role_color(role) for role in bio_top['Biological_Role']]

            bars_bio = ax4.bar(range(len(bio_names)), bio_scores, color=bio_colors, alpha=0.8)
            ax4.set_xticks(range(len(bio_names)))
            ax4.set_xticklabels(bio_names, rotation=45, ha='right')
            ax4.set_ylabel('Priority Score')
            ax4.set_title('Top 10 Candidati Biomarcatori')
            ax4.grid(axis='y', alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Nessun biomarcatore\ncandidato identificato',
                     ha='center', va='center', transform=ax4.transAxes, fontsize=14)
            ax4.set_title('Candidati Biomarcatori')

        plt.tight_layout()

        # Salva plot
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'fold_change_analysis.png')
            try:
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot salvato: {plot_path}")
            except Exception as e:
                logger.warning(f"Errore nel salvare plot: {e}")

        plt.close(fig)
        logger.info("Visualizzazioni create con successo")

    def _get_role_color(self, role):
        """Assegna colori ai ruoli biologici"""
        color_map = {
            'PATOGENO_CANDIDATO': '#FF6B6B',  # Rosso
            'PROTETTIVO_CANDIDATO': '#4ECDC4',  # Verde acqua
            'NEUTRO': '#FFA500',  # Arancione
            'NON_SIGNIFICATIVO': '#D3D3D3'  # Grigio chiaro
        }
        return color_map.get(role, '#D3D3D3')

    def save_fold_change_results(self, fc_df, biomarkers_df):
        """
        Salva tutti i risultati dell'analisi Fold Change

        Args:
            fc_df: DataFrame completo risultati
            biomarkers_df: DataFrame biomarcatori candidati
        """
        logger.info("Salvataggio risultati Fold Change Analysis...")

        # 1. Salva risultati completi
        full_path = os.path.join(self.output_dir, 'fold_change_analysis_completa.csv')
        fc_df.to_csv(full_path, index=False)

        # 2. Salva biomarcatori candidati
        biomarkers_path = os.path.join(self.output_dir, 'candidati_biomarcatori.csv')
        biomarkers_df.to_csv(biomarkers_path, index=False)

        # 3. Salva riassunto per categorie
        summary_data = []

        for role in fc_df['Biological_Role'].unique():
            role_data = fc_df[fc_df['Biological_Role'] == role]
            summary_data.append({
                'Categoria': role,
                'Numero_Batteri': len(role_data),
                'Percentuale': len(role_data) / len(fc_df) * 100,
                'FC_Medio': role_data['Fold_Change'].mean(),
                'FC_Mediano': role_data['Fold_Change'].median(),
                'Significativi': len(role_data[role_data['Statistically_Significant'] == True])
            })

        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(self.output_dir, 'fold_change_summary.csv')
        summary_df.to_csv(summary_path, index=False)

        logger.info(f"Risultati salvati in:")
        logger.info(f"  - Analisi completa: {full_path}")
        logger.info(f"  - Candidati biomarcatori: {biomarkers_path}")
        logger.info(f"  - Riassunto categorie: {summary_path}")

        return {
            'full_results_file': full_path,
            'biomarkers_file': biomarkers_path,
            'summary_file': summary_path
        }


def run_fold_change_analysis(csv_path, output_dir="./results_fold_change_analysis"):
    """
    Funzione principale per eseguire l'analisi Fold Change completa

    Args:
        csv_path: Percorso al dataset CSV
        output_dir: Directory per salvare risultati

    Returns:
        dict: Risultati completi dell'analisi
    """
    print("=" * 80)
    print("EXPLAINABILITY MODELLO BASELINE: FOLD CHANGE ANALYSIS")
    print("Dataset: Microbioma Cancro del Colon")
    print("Metodo: Analisi Differenze Biologiche Normal vs Cancer")
    print("=" * 80)

    # Inizializza analyzer
    analyzer = FoldChangeAnalyzer(output_dir)

    # 1. Carica dataset
    print("\n[1] Caricamento dataset microbioma...")
    X_data, y_data, y_labels, feature_names = analyzer.load_microbiome_dataset(csv_path)

    # 2. Calcola Fold Change Analysis
    print("\n[2] Calcolo Fold Change per tutti i batteri...")
    fc_df = analyzer.calculate_fold_change_analysis(X_data, y_data, feature_names)

    # 3. Identifica candidati biomarcatori
    print("\n[3] Identificazione candidati biomarcatori...")
    biomarkers_df = analyzer.identify_biomarker_candidates(fc_df)

    print("\n[DEBUG] Analisi dettagliata top 5 patogeni:")
    print("=" * 60)
    top_patogeni = fc_df[fc_df['Biological_Role'] == 'PATOGENO_CANDIDATO'].head(5)

    for _, row in top_patogeni.iterrows():
        print(f"\n{row['Batterio']}:")
        print(f"  Normal - Media: {row['Normal_Mean']:.8f}, Mediana: {row['Normal_Median']:.8f}")
        print(f"  Cancer - Media: {row['Cancer_Mean']:.8f}, Mediana: {row['Cancer_Median']:.8f}")
        print(f"  Fold Change: {row['Fold_Change']:.0f}x")
        print(f"  P-value: {row['T_Test_P_Value']:.2e}")
    print("=" * 60)

    # 4. Visualizza risultati
    print("\n[4] Creazione visualizzazioni...")
    analyzer.visualize_fold_change_results(fc_df, biomarkers_df, save_plot=True)

    # 5. Salva risultati
    print("\n[5] Salvataggio risultati...")
    file_paths = analyzer.save_fold_change_results(fc_df, biomarkers_df)

    # Stampa risultati principali
    print("\n" + "=" * 80)
    print("RISULTATI FINALI - DIFFERENZE BIOLOGICHE:")
    print("=" * 80)

    # Statistiche generali
    patogeni = len(fc_df[fc_df['Biological_Role'] == 'PATOGENO_CANDIDATO'])
    protettivi = len(fc_df[fc_df['Biological_Role'] == 'PROTETTIVO_CANDIDATO'])
    significativi = len(fc_df[fc_df['Statistically_Significant'] == True])

    print(f"\nSTATISTICHE GENERALI:")
    print(f"  - Batteri patogeni candidati: {patogeni}")
    print(f"  - Batteri protettivi candidati: {protettivi}")
    print(f"  - Statisticamente significativi: {significativi}")
    print(f"  - Candidati biomarcatori: {len(biomarkers_df)}")

    print(f"\nTOP 10 BATTERI PER FOLD CHANGE:")
    for _, row in fc_df.head(10).iterrows():
        direction = "↑" if row['Fold_Change'] > 1 else "↓"
        significance = "***" if row['Statistically_Significant'] else ""
        print(f"{row['Ranking_FC']:2d}. {row['Batterio']:<30} | "
              f"FC: {row['Fold_Change']:.2f}{direction} | "
              f"Ruolo: {row['Biological_Role']:<15} {significance}")

    if len(biomarkers_df) > 0:
        print(f"\nTOP 5 CANDIDATI BIOMARCATORI:")
        for i, (_, row) in enumerate(biomarkers_df.head(5).iterrows(), 1):
            print(f"{i}. {row['Batterio']}")
            print(f"   {row['Interpretazione_Clinica']}")

    print(f"\nRisultati salvati in: {output_dir}")

    return {
        'fold_change_results': fc_df,
        'biomarker_candidates': biomarkers_df,
        'file_paths': file_paths,
        'analyzer': analyzer
    }


# Script principale
if __name__ == "__main__":
    # Configurazione
    CSV_PATH = "df_cancro_colon_normalizzato.csv"
    OUTPUT_DIR = "./results_fold_change_analysis"

    try:
        print(" Avvio analisi Fold Change...")
        print(f" Dataset: {CSV_PATH}")
        print(f" Output: {OUTPUT_DIR}")

        # Esegui analisi completa
        results = run_fold_change_analysis(CSV_PATH, OUTPUT_DIR)

        print(f"\n Analisi Fold Change completata con successo!")
        print(f" File generati:")
        for file_type, file_path in results['file_paths'].items():
            print(f"   - {file_type}: {file_path}")

        # Insight biologici
        fc_results = results['fold_change_results']
        biomarkers = results['biomarker_candidates']

        print(f"\n INSIGHT BIOLOGICI:")
        max_fc = fc_results.iloc[0]
        print(f"1. Batterio con maggior aumento: {max_fc['Batterio']} (FC={max_fc['Fold_Change']:.1f}x)")

        min_fc = fc_results.iloc[-1]
        print(f"2. Batterio con maggior diminuzione: {min_fc['Batterio']} (FC={min_fc['Fold_Change']:.1f}x)")

        if len(biomarkers) > 0:
            print(f"3. Biomarcatore più promettente: {biomarkers.iloc[0]['Batterio']}")






    except FileNotFoundError:
        print(f" ERRORE: File {CSV_PATH} non trovato.")
        print("Assicurati che il file CSV sia nella directory corrente.")

    except Exception as e:
        print(f" ERRORE durante l'analisi: {e}")
