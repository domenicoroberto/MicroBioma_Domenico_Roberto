"""
Explainability per Microbioma - Modello Baseline: Random Forest Diretto
Implementazione Gini Importance per identificare batteri discriminanti nel cancro del colon
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import logging
import os

# Configurazione logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaselineRFExplainer:
    """
    Explainability per Modello Baseline: Random Forest applicato direttamente ai dati microbiomici
    Focus su Gini Importance per identificare batteri più discriminanti
    """

    def __init__(self, output_dir="./results_baseline_rf"):
        """
        Inizializza l'explainer per Random Forest Baseline

        Args:
            output_dir: Directory per salvare risultati
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Inizializzato BaselineRFExplainer - Output: {output_dir}")

    def load_microbiome_dataset(self, csv_path):
        """
        Carica il dataset del microbioma del cancro del colon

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

        # Crea target binario: Normal=0, Cancer=1
        target_mapping = {'Normal': 0, 'Cancer': 1}
        y_data = df_binary['Diagnosis'].map(target_mapping).values

        # Gestisci valori mancanti
        if np.isnan(X_data).any():
            logger.warning("Gestione valori mancanti: sostituzione con 0")
            X_data = np.nan_to_num(X_data, nan=0.0)

        logger.info(f"Dataset preparato:")
        logger.info(f"  - Shape: {X_data.shape}")
        logger.info(f"  - Normal (sani): {np.sum(y_data==0)} campioni")
        logger.info(f"  - Cancer (malati): {np.sum(y_data==1)} campioni")

        return X_data, y_data, bacterial_features

    def train_baseline_model(self, X_train, y_train, X_test, y_test):
        """
        Addestra il modello Random Forest Baseline sui dati grezzi

        Args:
            X_train, y_train: Dati di training
            X_test, y_test: Dati di test

        Returns:
            RandomForestClassifier: Modello addestrato
        """
        logger.info("Addestramento Random Forest Baseline...")
        logger.info(f"Training set: {X_train.shape[0]} campioni, {X_train.shape[1]} features")

        # Configura Random Forest per dati microbiomici ad alta dimensionalità
        rf_model = RandomForestClassifier(
            n_estimators=100,        # Numero alberi
            max_depth=None,          # Nessun limite profondità
            min_samples_split=2,     # Min campioni per split
            min_samples_leaf=1,      # Min campioni per foglia
            random_state=42,         # Riproducibilità
            n_jobs=-1                # Parallelizzazione
        )

        # Addestramento
        rf_model.fit(X_train, y_train)

        # Valutazione performance
        train_acc = rf_model.score(X_train, y_train)
        test_acc = rf_model.score(X_test, y_test)

        logger.info(f"Performance Modello Baseline:")
        logger.info(f"  - Training Accuracy: {train_acc:.3f}")
        logger.info(f"  - Test Accuracy: {test_acc:.3f}")
        logger.info(f"  - Gap Train/Test: {train_acc - test_acc:.3f}")

        # Predizioni per report dettagliato
        y_pred = rf_model.predict(X_test)

        # Salva report classificazione
        report = classification_report(y_test, y_pred,
                                     target_names=['Normal', 'Cancer'],
                                     output_dict=True)

        # Log metriche principali
        logger.info(f"Precision Cancer: {report['Cancer']['precision']:.3f}")
        logger.info(f"Recall Cancer: {report['Cancer']['recall']:.3f}")
        logger.info(f"F1-Score Cancer: {report['Cancer']['f1-score']:.3f}")

        return rf_model, {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'classification_report': report,
            'predictions': y_pred
        }

    def extract_gini_importance(self, model, feature_names):
        """
        Estrae Gini Importance dal Random Forest per identificare batteri discriminanti

        Args:
            model: Random Forest addestrato
            feature_names: Lista nomi delle specie batteriche

        Returns:
            pandas.DataFrame: Importance scores ordinati
        """
        logger.info("Estrazione Gini Importance...")

        # Estrai scores di importance dal modello
        gini_scores = model.feature_importances_

        # Crea DataFrame strutturato
        importance_df = pd.DataFrame({
            'Batterio': feature_names,
            'Gini_Importance': gini_scores
        })

        # Ordina per importance decrescente
        importance_df = importance_df.sort_values('Gini_Importance', ascending=False)
        importance_df.reset_index(drop=True, inplace=True)

        # Aggiungi ranking e percentuali
        importance_df['Ranking'] = range(1, len(importance_df) + 1)
        total_importance = importance_df['Gini_Importance'].sum()
        importance_df['Percentuale'] = (importance_df['Gini_Importance'] / total_importance) * 100
        importance_df['Percentuale_Cumulativa'] = importance_df['Percentuale'].cumsum()

        # Statistiche riassuntive
        logger.info(f"Gini Importance Statistics:")
        logger.info(f"  - Media: {np.mean(gini_scores):.4f}")
        logger.info(f"  - Deviazione Standard: {np.std(gini_scores):.4f}")
        logger.info(f"  - Massimo: {np.max(gini_scores):.4f}")
        logger.info(f"  - Top 10 rappresentano: {importance_df.head(10)['Percentuale'].sum():.1f}% del totale")

        return importance_df

    def analyze_top_discriminant_bacteria(self, importance_df, top_k=15):
        """
        Analizza i batteri più discriminanti per il cancro del colon

        Args:
            importance_df: DataFrame con importance scores
            top_k: Numero di top batteri da analizzare

        Returns:
            pandas.DataFrame: Analisi dei top batteri
        """
        logger.info(f"Analisi dei top {top_k} batteri più discriminanti...")

        # Seleziona top K batteri
        top_bacteria = importance_df.head(top_k).copy()

        # Riordina colonne per leggibilità
        analysis_df = top_bacteria[['Ranking', 'Batterio', 'Gini_Importance',
                                  'Percentuale', 'Percentuale_Cumulativa']].copy()

        # Aggiungi interpretazione importance
        analysis_df['Livello_Importanza'] = analysis_df['Gini_Importance'].apply(
            self._categorize_importance
        )

        # Log risultati chiave
        logger.info(f"Top {top_k} batteri identificati:")
        logger.info(f"  - Contributo cumulativo: {analysis_df['Percentuale'].sum():.1f}%")
        logger.info(f"  - Batterio più discriminante: {analysis_df.iloc[0]['Batterio']}")
        logger.info(f"  - Score massimo: {analysis_df.iloc[0]['Gini_Importance']:.4f}")

        return analysis_df

    def _categorize_importance(self, score):
        """Categorizza il livello di importance"""
        if score >= 0.01:
            return "ALTA"
        elif score >= 0.005:
            return "MEDIA"
        else:
            return "BASSA"

    def visualize_gini_results(self, analysis_df, save_plot=True):
        """
        Crea visualizzazioni per i risultati Gini Importance

        Args:
            analysis_df: DataFrame con analisi top batteri
            save_plot: Se salvare il plot
        """
        logger.info("Creazione visualizzazioni Gini Importance...")

        # Configura matplotlib backend per evitare errori
        import matplotlib
        matplotlib.use('Agg')  # Backend non-interattivo

        # Prepara dati per plotting
        bacteria_names = [name[:25] + '...' if len(name) > 25 else name
                         for name in analysis_df['Batterio']]
        importance_scores = analysis_df['Gini_Importance']
        percentages = analysis_df['Percentuale']

        # Crea figure con 2 subplot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Plot 1: Bar chart importance scores
        colors = plt.cm.viridis(np.linspace(0, 1, len(bacteria_names)))
        bars = ax1.bar(range(len(bacteria_names)), importance_scores,
                      color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

        ax1.set_title('Top 15 Batteri - Gini Importance Scores',
                     fontsize=14, fontweight='bold', pad=15)
        ax1.set_xlabel('Specie Batteriche', fontsize=12)
        ax1.set_ylabel('Gini Importance Score', fontsize=12)
        ax1.set_xticks(range(len(bacteria_names)))
        ax1.set_xticklabels(bacteria_names, rotation=45, ha='right', fontsize=10)
        ax1.grid(axis='y', alpha=0.3)

        # Aggiungi valori sopra le barre
        for i, (bar, score) in enumerate(zip(bars, importance_scores)):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                    f'{score:.3f}', ha='center', va='bottom', fontsize=9)

        # Plot 2: Pie chart contributi percentuali
        # Prendi top 10 per pie chart (più leggibile)
        top_10_names = [name[:20] for name in analysis_df.head(10)['Batterio']]
        top_10_percentages = analysis_df.head(10)['Percentuale']

        # Aggiungi categoria "Altri" se necessario
        if len(analysis_df) > 10:
            remaining_percentage = 100 - top_10_percentages.sum()
            top_10_names.append('Altri batteri')
            top_10_percentages = list(top_10_percentages) + [remaining_percentage]

        wedges, texts, autotexts = ax2.pie(top_10_percentages, labels=top_10_names,
                                          autopct='%1.1f%%', startangle=90,
                                          colors=plt.cm.Set3(np.linspace(0, 1, len(top_10_names))))

        ax2.set_title('Contributo Percentuale dei Top Batteri',
                     fontsize=14, fontweight='bold', pad=15)

        # Migliora leggibilità testi
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(9)

        plt.tight_layout()

        # Salva plot se richiesto
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'baseline_rf_gini_importance.png')
            try:
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot salvato: {plot_path}")
            except Exception as e:
                logger.warning(f"Errore nel salvare plot: {e}")
                logger.info("Plot creato ma non salvato, continuando...")

        # Chiudi la figura per evitare problemi di memoria
        plt.close(fig)
        logger.info("Visualizzazioni create con successo")

        # Opzionale: mostra plot solo se richiesto esplicitamente
        # plt.show()  # Commentato per evitare errori backend

    def save_baseline_results(self, importance_df, analysis_df, model_performance):
        """
        Salva tutti i risultati dell'analisi Baseline RF

        Args:
            importance_df: DataFrame completo importance
            analysis_df: DataFrame analisi top batteri
            model_performance: Dizionario con performance del modello
        """
        logger.info("Salvataggio risultati Baseline RF...")

        # 1. Salva importance completa
        full_path = os.path.join(self.output_dir, 'baseline_rf_gini_importance_completa.csv')
        importance_df.to_csv(full_path, index=False)

        # 2. Salva analisi top batteri
        top_path = os.path.join(self.output_dir, 'baseline_rf_top_batteri_discriminanti.csv')
        analysis_df.to_csv(top_path, index=False)

        # 3. Salva performance del modello
        performance_df = pd.DataFrame([
            {'Metrica': 'Training_Accuracy', 'Valore': model_performance['train_accuracy']},
            {'Metrica': 'Test_Accuracy', 'Valore': model_performance['test_accuracy']},
            {'Metrica': 'Precision_Cancer', 'Valore': model_performance['classification_report']['Cancer']['precision']},
            {'Metrica': 'Recall_Cancer', 'Valore': model_performance['classification_report']['Cancer']['recall']},
            {'Metrica': 'F1_Score_Cancer', 'Valore': model_performance['classification_report']['Cancer']['f1-score']}
        ])

        perf_path = os.path.join(self.output_dir, 'baseline_rf_performance.csv')
        performance_df.to_csv(perf_path, index=False)

        logger.info(f"Risultati salvati in:")
        logger.info(f"  - Importance completa: {full_path}")
        logger.info(f"  - Top batteri: {top_path}")
        logger.info(f"  - Performance: {perf_path}")

        return {
            'importance_file': full_path,
            'top_bacteria_file': top_path,
            'performance_file': perf_path
        }


def run_baseline_rf_explainability(csv_path, output_dir="./results_baseline_rf"):
    """
    Funzione principale per eseguire l'analisi completa del Modello Baseline RF

    Args:
        csv_path: Percorso al dataset CSV
        output_dir: Directory per salvare risultati

    Returns:
        dict: Risultati completi dell'analisi
    """
    print("=" * 70)
    print("EXPLAINABILITY MODELLO BASELINE: RANDOM FOREST DIRETTO")
    print("Dataset: Microbioma Cancro del Colon")
    print("Metodo: Gini Importance Analysis")
    print("=" * 70)

    # Inizializza explainer
    explainer = BaselineRFExplainer(output_dir)

    # 1. Carica dataset
    print("\n[1] Caricamento dataset microbioma...")
    X_data, y_data, feature_names = explainer.load_microbiome_dataset(csv_path)

    # 2. Split train/test stratificato
    print("\n[2] Split train/test stratificato...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.3, stratify=y_data, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} campioni")
    print(f"Test set: {X_test.shape[0]} campioni")

    # 3. Addestra Random Forest Baseline
    print("\n[3] Addestramento Random Forest Baseline...")
    rf_model, model_performance = explainer.train_baseline_model(X_train, y_train, X_test, y_test)

    # 4. Estrai Gini Importance
    print("\n[4] Estrazione Gini Importance...")
    importance_df = explainer.extract_gini_importance(rf_model, feature_names)

    # 5. Analizza top batteri discriminanti
    print("\n[5] Analisi batteri più discriminanti...")
    analysis_df = explainer.analyze_top_discriminant_bacteria(importance_df, top_k=15)

    # 6. Visualizza risultati
    print("\n[6] Creazione visualizzazioni...")
    explainer.visualize_gini_results(analysis_df, save_plot=True)

    # 7. Salva tutti i risultati
    print("\n[7] Salvataggio risultati...")
    file_paths = explainer.save_baseline_results(importance_df, analysis_df, model_performance)

    # Stampa risultati principali
    print("\n" + "=" * 70)
    print("RISULTATI FINALI - TOP 10 BATTERI PIÙ DISCRIMINANTI:")
    print("=" * 70)

    for _, row in analysis_df.head(10).iterrows():
        print(f"{row['Ranking']:2d}. {row['Batterio']:<35} | "
              f"Score: {row['Gini_Importance']:.4f} | "
              f"Contrib: {row['Percentuale']:.1f}% | "
              f"Importanza: {row['Livello_Importanza']}")

    print(f"\nPerformance Modello:")
    print(f"  - Test Accuracy: {model_performance['test_accuracy']:.3f}")
    print(f"  - Precision Cancer: {model_performance['classification_report']['Cancer']['precision']:.3f}")
    print(f"  - Recall Cancer: {model_performance['classification_report']['Cancer']['recall']:.3f}")

    print(f"\nRisultati salvati in: {output_dir}")

    return {
        'model': rf_model,
        'importance_dataframe': importance_df,
        'top_bacteria_analysis': analysis_df,
        'model_performance': model_performance,
        'file_paths': file_paths
    }


# Script principale
if __name__ == "__main__":
    # Configurazione
    CSV_PATH = "df_cancro_colon_normalizzato.csv"
    OUTPUT_DIR = "results_baseline_rf_explainability"

    try:
        # Esegui analisi completa
        results = run_baseline_rf_explainability(CSV_PATH, OUTPUT_DIR)

        print(f"\n Analisi Baseline RF completata con successo!")
        print(f"Tutti i file salvati in: {OUTPUT_DIR}")

    except FileNotFoundError:
        print(f" ERRORE: File {CSV_PATH} non trovato.")
        print("Assicurati che il file CSV sia nella directory corrente.")

    except Exception as e:
        print(f" ERRORE durante l'analisi: {e}")
        logger.error(f"Errore: {e}")