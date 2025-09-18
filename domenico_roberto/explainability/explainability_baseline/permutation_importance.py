"""
Explainability per Microbioma - Modello Baseline: Permutation Importance
Implementazione dedicata per identificare batteri realmente necessari per le predizioni
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
import logging
import os
import time

# Configurazione logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PermutationImportanceAnalyzer:
    """
    Analizzatore dedicato per Permutation Importance del Random Forest Baseline
    Focus su identificare batteri realmente necessari per le predizioni
    """

    def __init__(self, output_dir="./results_permutation_importance"):
        """
        Inizializza l'analizzatore Permutation Importance

        Args:
            output_dir: Directory per salvare risultati
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Inizializzato PermutationImportanceAnalyzer - Output: {output_dir}")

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
        logger.info(f"  - Normal (sani): {np.sum(y_data == 0)} campioni")
        logger.info(f"  - Cancer (malati): {np.sum(y_data == 1)} campioni")

        return X_data, y_data, bacterial_features

    def train_baseline_model(self, X_train, y_train, X_test, y_test):
        """
        Addestra il modello Random Forest Baseline per Permutation Importance

        Args:
            X_train, y_train: Dati di training
            X_test, y_test: Dati di test

        Returns:
            tuple: (modello, performance_dict)
        """
        logger.info("Addestramento Random Forest per Permutation Importance...")
        logger.info(f"Training set: {X_train.shape[0]} campioni, {X_train.shape[1]} features")

        # Random Forest ottimizzato per Permutation Importance
        rf_model = RandomForestClassifier(
            n_estimators=100,  # Numero alberi
            max_depth=None,  # Nessun limite profondità
            min_samples_split=2,  # Min campioni per split
            min_samples_leaf=1,  # Min campioni per foglia
            random_state=42,  # Riproducibilità
            n_jobs=-1  # Parallelizzazione
        )

        # Addestramento
        start_time = time.time()
        rf_model.fit(X_train, y_train)
        training_time = time.time() - start_time

        # Valutazione performance
        train_acc = rf_model.score(X_train, y_train)
        test_acc = rf_model.score(X_test, y_test)

        logger.info(f"Modello addestrato in {training_time:.2f} secondi")
        logger.info(f"Performance Modello:")
        logger.info(f"  - Training Accuracy: {train_acc:.3f}")
        logger.info(f"  - Test Accuracy: {test_acc:.3f}")

        # Report dettagliato
        y_pred = rf_model.predict(X_test)
        report = classification_report(y_test, y_pred,
                                       target_names=['Normal', 'Cancer'],
                                       output_dict=True)

        logger.info(f"  - Precision Cancer: {report['Cancer']['precision']:.3f}")
        logger.info(f"  - Recall Cancer: {report['Cancer']['recall']:.3f}")
        logger.info(f"  - F1-Score Cancer: {report['Cancer']['f1-score']:.3f}")

        return rf_model, {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'training_time': training_time,
            'classification_report': report,
            'predictions': y_pred
        }

    def calculate_permutation_importance(self, model, X_test, y_test, feature_names, n_repeats=10):
        """
        Calcola Permutation Importance con dettagli completi

        Args:
            model: Random Forest addestrato
            X_test, y_test: Dati di test per valutazione
            feature_names: Lista nomi delle specie batteriche
            n_repeats: Numero di ripetizioni per robustezza

        Returns:
            pandas.DataFrame: Permutation importance dettagliata
        """
        logger.info("Calcolo Permutation Importance...")
        logger.info(f"Eseguendo {n_repeats} ripetizioni per {len(feature_names)} batteri...")
        logger.info("Questo processo può richiedere alcuni minuti...")

        start_time = time.time()

        # Calcola baseline accuracy
        baseline_accuracy = model.score(X_test, y_test)
        logger.info(f"Baseline accuracy: {baseline_accuracy:.3f}")

        # Calcola permutation importance
        perm_result = permutation_importance(
            model, X_test, y_test,
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=-1,  # Parallelizzazione
            scoring='accuracy'
        )

        calculation_time = time.time() - start_time
        logger.info(f"Calcolo completato in {calculation_time:.1f} secondi")

        # Crea DataFrame strutturato
        perm_df = pd.DataFrame({
            'Batterio': feature_names,
            'Permutation_Importance_Mean': perm_result.importances_mean,
            'Permutation_Importance_Std': perm_result.importances_std,
            'Min_Importance': perm_result.importances_mean - perm_result.importances_std,
            'Max_Importance': perm_result.importances_mean + perm_result.importances_std
        })

        # Ordina per importance decrescente
        perm_df = perm_df.sort_values('Permutation_Importance_Mean', ascending=False)
        perm_df.reset_index(drop=True, inplace=True)

        # Aggiungi ranking
        perm_df['Ranking'] = range(1, len(perm_df) + 1)

        # Calcola percentuali (solo per importance positive)
        total_positive_importance = perm_df[perm_df['Permutation_Importance_Mean'] > 0][
            'Permutation_Importance_Mean'].sum()

        if total_positive_importance > 0:
            perm_df['Percentuale'] = (perm_df['Permutation_Importance_Mean'] / total_positive_importance * 100).clip(
                lower=0)
        else:
            perm_df['Percentuale'] = 0

        perm_df['Percentuale_Cumulativa'] = perm_df['Percentuale'].cumsum()

        # Aggiungi affidabilità e significatività
        perm_df['Affidabilita'] = perm_df.apply(
            lambda row: self._calculate_reliability(row['Permutation_Importance_Mean'],
                                                    row['Permutation_Importance_Std']),
            axis=1
        )

        perm_df['Significativita'] = perm_df.apply(
            lambda row: self._assess_significance(row['Permutation_Importance_Mean'],
                                                  row['Permutation_Importance_Std']),
            axis=1
        )

        # Categorizza impact sul modello
        perm_df['Impact_Category'] = perm_df['Permutation_Importance_Mean'].apply(self._categorize_impact)

        # Statistiche riassuntive
        positive_count = np.sum(perm_result.importances_mean > 0)
        negative_count = np.sum(perm_result.importances_mean < 0)
        zero_count = np.sum(perm_result.importances_mean == 0)

        logger.info(f"Risultati Permutation Importance:")
        logger.info(f"  - Batteri con importance positiva: {positive_count}")
        logger.info(f"  - Batteri con importance negativa: {negative_count}")
        logger.info(f"  - Batteri con importance zero: {zero_count}")
        logger.info(f"  - Media importance: {np.mean(perm_result.importances_mean):.4f}")
        logger.info(f"  - Massima importance: {np.max(perm_result.importances_mean):.4f}")

        return perm_df, {
            'baseline_accuracy': baseline_accuracy,
            'calculation_time': calculation_time,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'zero_count': zero_count
        }

    def _calculate_reliability(self, mean_importance, std_importance):
        """
        Calcola affidabilità del score basata su deviazione standard
        """
        if std_importance == 0:
            return "PERFETTA"

        if mean_importance > 0:
            cv = std_importance / mean_importance  # Coefficiente di variazione
            if cv < 0.1:
                return "ALTA"
            elif cv < 0.3:
                return "MEDIA"
            else:
                return "BASSA"
        else:
            return "NON_SIGNIFICATIVO"

    def _assess_significance(self, mean_importance, std_importance):
        """
        Valuta se l'importance è statisticamente significativa
        """
        if std_importance == 0:
            return "DETERMINISTICA" if mean_importance > 0 else "NULLO"

        # T-test approssimativo (mean / std)
        t_score = abs(mean_importance) / std_importance if std_importance > 0 else 0

        if t_score > 2:  # Approssimativamente p < 0.05
            return "SIGNIFICATIVA"
        elif t_score > 1:
            return "MODERATA"
        else:
            return "NON_SIGNIFICATIVA"

    def _categorize_impact(self, importance_value):
        """
        Categorizza l'impatto del batterio sul modello
        """
        if importance_value > 0.01:
            return "CRITICO"
        elif importance_value > 0.005:
            return "ALTO"
        elif importance_value > 0.001:
            return "MEDIO"
        elif importance_value > 0:
            return "BASSO"
        elif importance_value == 0:
            return "NEUTRO"
        else:
            return "DANNOSO"  # Importance negativa

    def analyze_critical_bacteria(self, perm_df, top_k=15):
        """
        Analizza i batteri più critici per le predizioni del modello

        Args:
            perm_df: DataFrame con permutation importance
            top_k: Numero di top batteri da analizzare

        Returns:
            pandas.DataFrame: Analisi dei batteri critici
        """
        logger.info(f"Analisi dei {top_k} batteri più critici per le predizioni...")

        # Filtra batteri con importance positiva e significativa
        critical_bacteria = perm_df[
            (perm_df['Permutation_Importance_Mean'] > 0) &
            (perm_df['Significativita'].isin(['SIGNIFICATIVA', 'MODERATA']))
            ].head(top_k).copy()

        if len(critical_bacteria) == 0:
            logger.warning("Nessun batterio con importance significativa trovato!")
            critical_bacteria = perm_df.head(top_k).copy()

        # Aggiungi interpretazione
        critical_bacteria['Interpretazione'] = critical_bacteria.apply(
            self._generate_interpretation, axis=1
        )

        # Riordina colonne per leggibilità
        analysis_columns = [
            'Ranking', 'Batterio', 'Permutation_Importance_Mean', 'Permutation_Importance_Std',
            'Percentuale', 'Affidabilita', 'Significativita', 'Impact_Category', 'Interpretazione'
        ]

        critical_bacteria = critical_bacteria[analysis_columns]

        # Statistiche riassuntive
        logger.info(f"Batteri critici identificati: {len(critical_bacteria)}")
        logger.info(f"Contributo cumulativo: {critical_bacteria['Percentuale'].sum():.1f}%")

        high_reliability = critical_bacteria[critical_bacteria['Affidabilita'] == 'ALTA']
        logger.info(f"Batteri con alta affidabilità: {len(high_reliability)}")

        return critical_bacteria

    def _generate_interpretation(self, row):
        """
        Genera interpretazione testuale per un batterio
        """
        bacterium = row['Batterio']
        importance = row['Permutation_Importance_Mean']
        reliability = row['Affidabilita']
        impact = row['Impact_Category']

        # Interpretazione base
        if importance > 0:
            if impact == "CRITICO":
                base = f"ESSENZIALE: {bacterium} è cruciale per le predizioni del modello"
            elif impact == "ALTO":
                base = f"IMPORTANTE: {bacterium} contribuisce significativamente alle decisioni"
            elif impact == "MEDIO":
                base = f"RILEVANTE: {bacterium} ha un ruolo moderato nelle predizioni"
            else:
                base = f"MINORE: {bacterium} ha un piccolo impatto sulle decisioni"
        else:
            base = f"DANNOSO: {bacterium} peggiora le predizioni quando presente"

        # Aggiungi affidabilità
        if reliability == "ALTA":
            confidence = " (risultato molto affidabile)"
        elif reliability == "MEDIA":
            confidence = " (risultato moderatamente affidabile)"
        else:
            confidence = " (risultato poco affidabile)"

        return base + confidence

    def visualize_permutation_results(self, critical_bacteria, perm_stats, save_plot=True):
        """
        Crea visualizzazioni per i risultati Permutation Importance

        Args:
            critical_bacteria: DataFrame con batteri critici
            perm_stats: Statistiche del calcolo
            save_plot: Se salvare il plot
        """
        logger.info("Creazione visualizzazioni Permutation Importance...")

        # Configura matplotlib backend
        import matplotlib
        matplotlib.use('Agg')

        # Prepara dati per plotting
        bacteria_names = [name[:25] + '...' if len(name) > 25 else name
                          for name in critical_bacteria['Batterio']]
        importance_means = critical_bacteria['Permutation_Importance_Mean']
        importance_stds = critical_bacteria['Permutation_Importance_Std']
        reliability_colors = [self._get_reliability_color(rel) for rel in critical_bacteria['Affidabilita']]

        # Crea figure con 4 subplot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))

        # Plot 1: Bar chart con error bars
        x_pos = np.arange(len(bacteria_names))
        bars = ax1.bar(x_pos, importance_means, yerr=importance_stds,
                       color=reliability_colors, alpha=0.8, capsize=5,
                       edgecolor='black', linewidth=0.5)

        ax1.set_title('Top 15 Batteri - Permutation Importance', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Specie Batteriche')
        ax1.set_ylabel('Permutation Importance Score')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bacteria_names, rotation=45, ha='right', fontsize=10)
        ax1.grid(axis='y', alpha=0.3)

        # Aggiungi valori sopra le barre
        for i, (bar, mean_val, std_val) in enumerate(zip(bars, importance_means, importance_stds)):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std_val + 0.001,
                     f'{mean_val:.3f}', ha='center', va='bottom', fontsize=9)

        # Plot 2: Distribuzione delle categorie di impatto
        impact_counts = critical_bacteria['Impact_Category'].value_counts()
        colors_impact = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(impact_counts)))

        wedges, texts, autotexts = ax2.pie(impact_counts.values, labels=impact_counts.index,
                                           autopct='%1.1f%%', colors=colors_impact, startangle=90)
        ax2.set_title('Distribuzione Categorie di Impatto', fontsize=14, fontweight='bold')

        # Plot 3: Reliability vs Importance scatter
        reliability_mapping = {'ALTA': 3, 'MEDIA': 2, 'BASSA': 1, 'NON_SIGNIFICATIVO': 0, 'PERFETTA': 4}
        reliability_scores = [reliability_mapping.get(rel, 0) for rel in critical_bacteria['Affidabilita']]

        scatter = ax3.scatter(importance_means, reliability_scores,
                              c=reliability_colors, s=100, alpha=0.7, edgecolors='black')
        ax3.set_xlabel('Permutation Importance')
        ax3.set_ylabel('Livello Affidabilità')
        ax3.set_title('Importance vs Affidabilità', fontsize=14, fontweight='bold')
        ax3.set_yticks([0, 1, 2, 3, 4])
        ax3.set_yticklabels(['Non Sig.', 'Bassa', 'Media', 'Alta', 'Perfetta'])
        ax3.grid(alpha=0.3)

        # Plot 4: Statistiche generali
        stats_labels = ['Positivi', 'Negativi', 'Zero']
        stats_values = [perm_stats['positive_count'], perm_stats['negative_count'], perm_stats['zero_count']]
        colors_stats = ['green', 'red', 'gray']

        bars_stats = ax4.bar(stats_labels, stats_values, color=colors_stats, alpha=0.7)
        ax4.set_title('Distribuzione Importance nel Dataset', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Numero di Batteri')

        # Aggiungi valori sopra le barre
        for bar, value in zip(bars_stats, stats_values):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     str(value), ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.tight_layout()

        # Salva plot
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'permutation_importance_analysis.png')
            try:
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot salvato: {plot_path}")
            except Exception as e:
                logger.warning(f"Errore nel salvare plot: {e}")

        plt.close(fig)
        logger.info("Visualizzazioni create con successo")

    def _get_reliability_color(self, reliability):
        """Assegna colori in base all'affidabilità"""
        color_map = {
            'PERFETTA': '#2E8B57',  # Verde scuro
            'ALTA': '#32CD32',  # Verde lime
            'MEDIA': '#FFD700',  # Oro
            'BASSA': '#FF6347',  # Rosso pomodoro
            'NON_SIGNIFICATIVO': '#808080'  # Grigio
        }
        return color_map.get(reliability, '#808080')

    def save_permutation_results(self, perm_df, critical_bacteria, model_performance, perm_stats):
        """
        Salva tutti i risultati dell'analisi Permutation Importance

        Args:
            perm_df: DataFrame completo permutation importance
            critical_bacteria: DataFrame batteri critici
            model_performance: Performance del modello
            perm_stats: Statistiche del calcolo
        """
        logger.info("Salvataggio risultati Permutation Importance...")

        # 1. Salva permutation importance completa
        full_path = os.path.join(self.output_dir, 'permutation_importance_completa.csv')
        perm_df.to_csv(full_path, index=False)

        # 2. Salva batteri critici
        critical_path = os.path.join(self.output_dir, 'batteri_critici_permutation.csv')
        critical_bacteria.to_csv(critical_path, index=False)

        # 3. Salva statistiche e performance
        stats_data = {
            'Metrica': [
                'Test_Accuracy', 'Training_Time_Seconds', 'Calculation_Time_Seconds',
                'Baseline_Accuracy', 'Batteri_Importance_Positiva', 'Batteri_Importance_Negativa',
                'Batteri_Importance_Zero', 'Max_Importance', 'Mean_Importance'
            ],
            'Valore': [
                model_performance['test_accuracy'],
                model_performance['training_time'],
                perm_stats['calculation_time'],
                perm_stats['baseline_accuracy'],
                perm_stats['positive_count'],
                perm_stats['negative_count'],
                perm_stats['zero_count'],
                perm_df['Permutation_Importance_Mean'].max(),
                perm_df['Permutation_Importance_Mean'].mean()
            ]
        }

        stats_df = pd.DataFrame(stats_data)
        stats_path = os.path.join(self.output_dir, 'permutation_statistics.csv')
        stats_df.to_csv(stats_path, index=False)

        logger.info(f"Risultati salvati in:")
        logger.info(f"  - Importance completa: {full_path}")
        logger.info(f"  - Batteri critici: {critical_path}")
        logger.info(f"  - Statistiche: {stats_path}")

        return {
            'importance_file': full_path,
            'critical_bacteria_file': critical_path,
            'statistics_file': stats_path
        }


def run_permutation_importance_analysis(csv_path, output_dir="./results_permutation_importance", n_repeats=10):
    """
    Funzione principale per eseguire l'analisi Permutation Importance completa

    Args:
        csv_path: Percorso al dataset CSV
        output_dir: Directory per salvare risultati
        n_repeats: Numero di ripetizioni per robustezza

    Returns:
        dict: Risultati completi dell'analisi
    """
    print("=" * 80)
    print("EXPLAINABILITY MODELLO BASELINE: PERMUTATION IMPORTANCE")
    print("Dataset: Microbioma Cancro del Colon")
    print("Metodo: Analisi Necessity-Based dei Batteri")
    print("=" * 80)

    # Inizializza analyzer
    analyzer = PermutationImportanceAnalyzer(output_dir)

    # 1. Carica dataset
    print("\n[1] Caricamento dataset microbioma...")
    X_data, y_data, feature_names = analyzer.load_microbiome_dataset(csv_path)

    # 2. Split train/test stratificato
    print("\n[2] Split train/test stratificato...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.3, stratify=y_data, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} campioni")
    print(f"Test set: {X_test.shape[0]} campioni")

    # 3. Addestra Random Forest
    print("\n[3] Addestramento Random Forest...")
    rf_model, model_performance = analyzer.train_baseline_model(X_train, y_train, X_test, y_test)

    # 4. Calcola Permutation Importance
    print(f"\n[4] Calcolo Permutation Importance ({n_repeats} ripetizioni)...")
    print("ATTENZIONE: Questo processo può richiedere diversi minuti...")
    perm_df, perm_stats = analyzer.calculate_permutation_importance(
        rf_model, X_test, y_test, feature_names, n_repeats=n_repeats
    )

    # 5. Analizza batteri critici
    print("\n[5] Analisi batteri critici per le predizioni...")
    critical_bacteria = analyzer.analyze_critical_bacteria(perm_df, top_k=15)

    # 6. Visualizza risultati
    print("\n[6] Creazione visualizzazioni...")
    analyzer.visualize_permutation_results(critical_bacteria, perm_stats, save_plot=True)

    # 7. Salva risultati
    print("\n[7] Salvataggio risultati...")
    file_paths = analyzer.save_permutation_results(perm_df, critical_bacteria, model_performance, perm_stats)

    # Stampa risultati principali
    print("\n" + "=" * 80)
    print("RISULTATI FINALI - BATTERI PIÙ CRITICI (PERMUTATION IMPORTANCE):")
    print("=" * 80)

    print(f"\nSTATISTICHE GENERALI:")
    print(f"  - Tempo calcolo: {perm_stats['calculation_time']:.1f} secondi")
    print(f"  - Batteri con importance positiva: {perm_stats['positive_count']}")
    print(f"  - Batteri con importance negativa: {perm_stats['negative_count']}")
    print(f"  - Test accuracy: {model_performance['test_accuracy']:.3f}")

    print(f"\nTOP 10 BATTERI CRITICI:")
    for _, row in critical_bacteria.head(10).iterrows():
        print(f"{row['Ranking']:2d}. {row['Batterio']:<30} | "
              f"Score: {row['Permutation_Importance_Mean']:.4f} ± {row['Permutation_Importance_Std']:.4f} | "
              f"Impact: {row['Impact_Category']:<8} | Affid: {row['Affidabilita']}")

    # Mostra interpretazioni per i top 5
    print(f"\nINTERPRETAZIONI TOP 5:")
    for i, (_, row) in enumerate(critical_bacteria.head(5).iterrows(), 1):
        print(f"{i}. {row['Interpretazione']}")

    print(f"\nRisultati salvati in: {output_dir}")

    return {
        'model': rf_model,
        'permutation_importance_df': perm_df,
        'critical_bacteria': critical_bacteria,
        'model_performance': model_performance,
        'permutation_stats': perm_stats,
        'file_paths': file_paths
    }


# Script principale
if __name__ == "__main__":
    # Configurazione
    CSV_PATH = "df_cancro_colon_normalizzato.csv"
    OUTPUT_DIR = "./results_permutation_importance"
    N_REPEATS = 10  # Numero di ripetizioni (aumenta per più robustezza)

    try:
        print(" Avvio analisi Permutation Importance...")
        print(f" Dataset: {CSV_PATH}")
        print(f" Ripetizioni: {N_REPEATS}")
        print(f" Output: {OUTPUT_DIR}")

        # Esegui analisi completa
        results = run_permutation_importance_analysis(CSV_PATH, OUTPUT_DIR, N_REPEATS)

        print(f"\n Analisi Permutation Importance completata con successo!")
        print(f" File generati:")
        for file_type, file_path in results['file_paths'].items():
            print(f"   - {file_type}: {file_path}")

    except FileNotFoundError:
        print(f"ERRORE: File {CSV_PATH} non trovato.")
        print("Assicurati che il file CSV sia nella directory corrente.")

    except Exception as e:
        print(f" ERRORE durante l'analisi: {e}")
