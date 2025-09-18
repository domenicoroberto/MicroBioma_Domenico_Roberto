"""
Meta-Confronto: Baseline RF vs SAE+RF
Analisi comparativa semplice per identificare batteri comuni tra i due approcci
+ Istogramma (PNG) dei batteri in comune
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaselineVsSAEComparator:
    """
    Confronta i risultati finali di Baseline RF vs SAE+RF
    """

    def __init__(self, output_dir="./results_meta_comparison"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Meta-comparatore inizializzato - Output: {output_dir}")

    def load_comparison_results(self, baseline_consensus_file, sae_consensus_file):
        """
        Carica i file di consenso da entrambi gli approcci

        Args:
            baseline_consensus_file: CSV con biomarcatori consenso Baseline
            sae_consensus_file: CSV con biomarcatori consenso SAE

        Returns:
            tuple: (baseline_df, sae_df)
        """
        logger.info("Caricamento risultati di consenso...")

        try:
            baseline_df = pd.read_csv(baseline_consensus_file)
            logger.info(f"Baseline caricato: {len(baseline_df)} biomarcatori")
        except FileNotFoundError:
            logger.error(f"File Baseline non trovato: {baseline_consensus_file}")
            return None, None

        try:
            sae_df = pd.read_csv(sae_consensus_file)
            logger.info(f"SAE caricato: {len(sae_df)} biomarcatori")
        except FileNotFoundError:
            logger.error(f"File SAE non trovato: {sae_consensus_file}")
            return None, None

        return baseline_df, sae_df

    def analyze_overlap(self, baseline_df, sae_df, top_k=20):
        """
        Analizza l'overlap tra i top batteri dei due approcci

        Args:
            baseline_df: DataFrame consenso Baseline
            sae_df: DataFrame consenso SAE
            top_k: Numero di top batteri da considerare

        Returns:
            dict: Risultati dell'analisi di overlap
        """
        logger.info(f"Analisi overlap per top {top_k} batteri...")

        # Prendi top batteri da entrambi
        baseline_top = set(baseline_df.head(top_k)['Batterio'].tolist())
        sae_top = set(sae_df.head(top_k)['Batterio'].tolist())

        # Calcola overlap
        common_bacteria = baseline_top.intersection(sae_top)
        baseline_only = baseline_top - sae_top
        sae_only = sae_top - baseline_top

        # Statistiche
        overlap_percentage = len(common_bacteria) / top_k * 100

        results = {
            'top_k': top_k,
            'common_bacteria': list(common_bacteria),
            'baseline_only': list(baseline_only),
            'sae_only': list(sae_only),
            'overlap_count': len(common_bacteria),
            'overlap_percentage': overlap_percentage,
            'baseline_unique': len(baseline_only),
            'sae_unique': len(sae_only)
        }

        logger.info(f"Overlap analysis:")
        logger.info(f"  - Batteri comuni: {len(common_bacteria)}/{top_k} ({overlap_percentage:.1f}%)")
        logger.info(f"  - Solo Baseline: {len(baseline_only)}")
        logger.info(f"  - Solo SAE: {len(sae_only)}")

        return results

    def compare_consensus_scores(self, baseline_df, sae_df):
        """
        Confronta i consensus scores tra i due approcci

        Args:
            baseline_df: DataFrame consenso Baseline
            sae_df: DataFrame consenso SAE

        Returns:
            pd.DataFrame: DataFrame con confronto scores
        """
        logger.info("Confronto consensus scores...")

        # Merge sui batteri comuni
        baseline_scores = baseline_df[['Batterio', 'Consensus_Score']].copy()
        baseline_scores.columns = ['Batterio', 'Baseline_Score']

        sae_scores = sae_df[['Batterio', 'SAE_Consensus_Score']].copy()
        sae_scores.columns = ['Batterio', 'SAE_Score']

        # Merge completo per vedere tutti i batteri
        merged = pd.merge(baseline_scores, sae_scores, on='Batterio', how='outer')
        merged = merged.fillna(0)  # Score 0 se non presente

        # Aggiungi informazioni su presenza
        merged['In_Baseline'] = merged['Baseline_Score'] > 0
        merged['In_SAE'] = merged['SAE_Score'] > 0
        merged['In_Both'] = merged['In_Baseline'] & merged['In_SAE']

        # Ordina per somma degli scores
        merged['Combined_Score'] = merged['Baseline_Score'] + merged['SAE_Score']
        merged = merged.sort_values('Combined_Score', ascending=False)
        merged['Rank'] = range(1, len(merged) + 1)

        # Calcola correlazione per batteri comuni
        common_bacteria = merged[merged['In_Both']]
        if len(common_bacteria) > 3:
            corr, p_val = spearmanr(common_bacteria['Baseline_Score'],
                                    common_bacteria['SAE_Score'])
            logger.info(f"Correlazione scores (batteri comuni): {corr:.3f} (p={p_val:.3f})")
        else:
            corr, p_val = np.nan, np.nan
            logger.info("Troppo pochi batteri comuni per calcolare correlazione")

        return merged, corr, p_val

    def analyze_method_agreement(self, baseline_df, sae_df):
        """
        Analizza l'accordo tra metodi specifici

        Returns:
            dict: Statistiche di accordo per metodo
        """
        logger.info("Analisi accordo tra metodi...")

        # Estrai informazioni sui metodi (assumendo colonne standard)
        baseline_methods = {}
        sae_methods = {}

        # Per Baseline
        if 'In_Gini_Top' in baseline_df.columns:
            baseline_methods['gini'] = set(baseline_df[baseline_df['In_Gini_Top']]['Batterio'])
        if 'In_Permutation_Top' in baseline_df.columns:
            baseline_methods['permutation'] = set(baseline_df[baseline_df['In_Permutation_Top']]['Batterio'])
        if 'In_FC_Significant' in baseline_df.columns:
            baseline_methods['foldchange'] = set(baseline_df[baseline_df['In_FC_Significant']]['Batterio'])

        # Per SAE
        if 'In_SAE_Gini_Top' in sae_df.columns:
            sae_methods['gini'] = set(sae_df[sae_df['In_SAE_Gini_Top']]['Batterio'])
        if 'In_SAE_Permutation_Top' in sae_df.columns:
            sae_methods['permutation'] = set(sae_df[sae_df['In_SAE_Permutation_Top']]['Batterio'])
        if 'In_SAE_FC_Significant' in sae_df.columns:
            sae_methods['foldchange'] = set(sae_df[sae_df['In_SAE_FC_Significant']]['Batterio'])

        # Confronta metodi
        method_agreement = {}
        for method in ['gini', 'permutation', 'foldchange']:
            if method in baseline_methods and method in sae_methods:
                baseline_set = baseline_methods[method]
                sae_set = sae_methods[method]
                common = baseline_set.intersection(sae_set)

                method_agreement[method] = {
                    'baseline_count': len(baseline_set),
                    'sae_count': len(sae_set),
                    'common_count': len(common),
                    'common_bacteria': list(common),
                    'agreement_rate': len(common) / len(baseline_set.union(sae_set)) * 100 if baseline_set.union(
                        sae_set) else 0
                }

        return method_agreement

    def create_consensus_categories_comparison(self, baseline_df, sae_df):
        """
        Confronta le categorie di consenso tra i due approcci

        Returns:
            pd.DataFrame: Confronto categorie
        """
        logger.info("Confronto categorie di consenso...")

        # Mappa batteri alle categorie
        baseline_cats = baseline_df[['Batterio', 'Consensus_Category']].copy()
        baseline_cats.columns = ['Batterio', 'Baseline_Category']

        sae_cats = sae_df[['Batterio', 'SAE_Consensus_Category']].copy()
        sae_cats.columns = ['Batterio', 'SAE_Category']

        # Merge
        category_comparison = pd.merge(baseline_cats, sae_cats, on='Batterio', how='outer')
        category_comparison = category_comparison.fillna('NON_PRESENTE')

        # Aggiungi colonna di accordo
        category_comparison['Categories_Match'] = False

        # Logica di matching semplificata
        for idx, row in category_comparison.iterrows():
            baseline_cat = str(row['Baseline_Category'])
            sae_cat = str(row['SAE_Category'])

            # Rimuovi prefissi per confronto
            baseline_clean = baseline_cat.replace('CONSENSO_', '').replace('SOLO_', '')
            sae_clean = sae_cat.replace('SAE_CONSENSO_', '').replace('SAE_SOLO_', '')

            if baseline_clean == sae_clean:
                category_comparison.at[idx, 'Categories_Match'] = True

        return category_comparison

    def plot_common_bacteria_histogram(self, score_comparison: pd.DataFrame, top_n: int = 20):
        """Crea un PNG con istogramma dei batteri in comune (Baseline vs SAE).

        - Mostra barre affiancate per i due punteggi (Baseline_Score, SAE_Score)
        - Ordina per Combined_Score e prende i primi `top_n`
        """
        logger.info("Creazione istogramma batteri comuni...")
        df = score_comparison[score_comparison['In_Both']].copy()

        # Path output
        plot_path = os.path.join(self.output_dir, 'common_bacteria_histogram.png')

        if df.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, 'Nessun batterio comune', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            plt.tight_layout()
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Istogramma (vuoto) salvato in: {plot_path}")
            return plot_path

        # Ordina e seleziona top_n
        df = df.sort_values('Combined_Score', ascending=False).head(top_n).reset_index(drop=True)

        def _shorten(name: str, n: int = 24) -> str:
            return name if len(name) <= n else name[: n - 3] + '...'

        labels = df['Batterio'].apply(_shorten).tolist()
        x = np.arange(len(df))
        width = 0.4

        fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.8), 6))
        ax.bar(x - width / 2, df['Baseline_Score'], width, label='Baseline')
        ax.bar(x + width / 2, df['SAE_Score'], width, label='SAE')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Consensus Score')
        ax.set_title(f'Batteri comuni (Top {len(df)}) — Baseline vs SAE')
        ax.legend()

        # Annotazioni (Combined_Score sopra il gruppo di barre)
        combined = df['Combined_Score'].values
        for i, tot in enumerate(combined):
            ax.text(i, max(df['Baseline_Score'][i], df['SAE_Score'][i]) + (0.02 * max(combined)),
                    f"{tot:.3f}", ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Istogramma salvato in: {plot_path}")
        return plot_path

    def visualize_comparison(self, overlap_results, score_comparison, method_agreement):
        """
        Crea visualizzazioni del confronto (multi-plot)
        """
        logger.info("Creazione visualizzazioni...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Overlap bar chart
        categories = ['Comuni', 'Solo Baseline', 'Solo SAE']
        values = [overlap_results['overlap_count'],
                  overlap_results['baseline_unique'],
                  overlap_results['sae_unique']]
        colors = ['green', 'blue', 'red']

        bars = axes[0, 0].bar(categories, values, color=colors, alpha=0.7)
        axes[0, 0].set_title(f"Overlap Top {overlap_results['top_k']} Batteri")
        axes[0, 0].set_ylabel('Numero Batteri')

        # Aggiungi percentuali
        for bar, value in zip(bars, values):
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                            f'{value}', ha='center', va='bottom', fontweight='bold')

        # Plot 2: Scatter plot scores (solo batteri comuni)
        common_bacteria_scores = score_comparison[score_comparison['In_Both']]
        if len(common_bacteria_scores) > 0:
            axes[0, 1].scatter(common_bacteria_scores['Baseline_Score'],
                               common_bacteria_scores['SAE_Score'], alpha=0.6)
            axes[0, 1].set_xlabel('Baseline Consensus Score')
            axes[0, 1].set_ylabel('SAE Consensus Score')
            axes[0, 1].set_title('Correlazione Consensus Scores')

            # Linea di regressione
            if len(common_bacteria_scores) > 3:
                z = np.polyfit(common_bacteria_scores['Baseline_Score'],
                               common_bacteria_scores['SAE_Score'], 1)
                p = np.poly1d(z)
                axes[0, 1].plot(common_bacteria_scores['Baseline_Score'],
                                p(common_bacteria_scores['Baseline_Score']), "r--", alpha=0.8)
        else:
            axes[0, 1].text(0.5, 0.5, 'Nessun batterio comune\ncon scores > 0',
                            ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Correlazione Consensus Scores')

        # Plot 3: Method agreement
        if method_agreement:
            methods = list(method_agreement.keys())
            agreement_rates = [method_agreement[m]['agreement_rate'] for m in methods]

            bars = axes[1, 0].bar(methods, agreement_rates, color='orange', alpha=0.7)
            axes[1, 0].set_title('Agreement Rate per Metodo')
            axes[1, 0].set_ylabel('Agreement Rate (%)')
            axes[1, 0].set_ylim(0, 100)

            for bar, rate in zip(bars, agreement_rates):
                axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                                f'{rate:.1f}%', ha='center', va='bottom')
        else:
            axes[1, 0].text(0.5, 0.5, 'Dati metodi\nnon disponibili',
                            ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Agreement Rate per Metodo')

        # Plot 4: Top batteri comuni
        top_common = score_comparison[score_comparison['In_Both']].head(10)
        if len(top_common) > 0:
            bacteria_names = [name[:15] + '...' if len(name) > 15 else name
                              for name in top_common['Batterio']]
            combined_scores = top_common['Combined_Score']

            axes[1, 1].barh(range(len(bacteria_names)), combined_scores, color='purple', alpha=0.7)
            axes[1, 1].set_yticks(range(len(bacteria_names)))
            axes[1, 1].set_yticklabels(bacteria_names)
            axes[1, 1].set_xlabel('Combined Score (Baseline + SAE)')
            axes[1, 1].set_title('Top 10 Batteri Comuni')
            axes[1, 1].invert_yaxis()
        else:
            axes[1, 1].text(0.5, 0.5, 'Nessun batterio comune',
                            ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Top 10 Batteri Comuni')

        plt.tight_layout()

        # Salva
        plot_path = os.path.join(self.output_dir, 'baseline_vs_sae_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Visualizzazioni salvate: {plot_path}")
        return plot_path

    def save_results(self, overlap_results, score_comparison, method_agreement, category_comparison):
        """
        Salva tutti i risultati
        """
        logger.info("Salvataggio risultati meta-confronto...")

        # 1. Overlap results
        overlap_df = pd.DataFrame([
            {'Metrica': 'Top_K_Considerati', 'Valore': overlap_results['top_k']},
            {'Metrica': 'Batteri_Comuni', 'Valore': overlap_results['overlap_count']},
            {'Metrica': 'Percentuale_Overlap', 'Valore': overlap_results['overlap_percentage']},
            {'Metrica': 'Solo_Baseline', 'Valore': overlap_results['baseline_unique']},
            {'Metrica': 'Solo_SAE', 'Valore': overlap_results['sae_unique']}
        ])

        overlap_path = os.path.join(self.output_dir, 'overlap_statistics.csv')
        overlap_df.to_csv(overlap_path, index=False)

        # 2. Score comparison
        score_path = os.path.join(self.output_dir, 'consensus_scores_comparison.csv')
        score_comparison.to_csv(score_path, index=False)

        # 3. Common bacteria details
        common_bacteria = score_comparison[score_comparison['In_Both']].copy()
        common_path = os.path.join(self.output_dir, 'common_bacteria_detailed.csv')
        common_bacteria.to_csv(common_path, index=False)

        # 4. Method agreement
        if method_agreement:
            method_data = []
            for method, data in method_agreement.items():
                method_data.append({
                    'Method': method,
                    'Baseline_Count': data['baseline_count'],
                    'SAE_Count': data['sae_count'],
                    'Common_Count': data['common_count'],
                    'Agreement_Rate': data['agreement_rate']
                })

            method_df = pd.DataFrame(method_data)
            method_path = os.path.join(self.output_dir, 'method_agreement.csv')
            method_df.to_csv(method_path, index=False)

        logger.info(f"Risultati salvati in: {self.output_dir}")

        return {
            'overlap_file': overlap_path,
            'scores_file': score_path,
            'common_bacteria_file': common_path,
            'method_agreement_file': method_path if method_agreement else None
        }


def run_meta_comparison(baseline_consensus_file, sae_consensus_file, top_k=20):
    """
    Esegue il confronto completo tra Baseline e SAE+RF

    Args:
        baseline_consensus_file: Path al CSV consenso Baseline
        sae_consensus_file: Path al CSV consenso SAE
        top_k: Numero di top batteri da considerare
    """
    print("=" * 70)
    print("META-CONFRONTO: BASELINE RF vs SAE+RF")
    print("=" * 70)

    comparator = BaselineVsSAEComparator()

    # 1. Carica risultati
    print(f"\n[1] Caricamento risultati di consenso...")
    baseline_df, sae_df = comparator.load_comparison_results(baseline_consensus_file, sae_consensus_file)

    if baseline_df is None or sae_df is None:
        print(" Impossibile caricare i file. Verifica i percorsi.")
        return None

    # 2. Analisi overlap
    print(f"\n[2] Analisi overlap top {top_k} batteri...")
    overlap_results = comparator.analyze_overlap(baseline_df, sae_df, top_k)

    # 3. Confronto scores
    print(f"\n[3] Confronto consensus scores...")
    score_comparison, correlation, p_value = comparator.compare_consensus_scores(baseline_df, sae_df)

    # 4. Accordo tra metodi
    print(f"\n[4] Analisi accordo tra metodi...")
    method_agreement = comparator.analyze_method_agreement(baseline_df, sae_df)

    # 5. Confronto categorie
    print(f"\n[5] Confronto categorie di consenso...")
    category_comparison = comparator.create_consensus_categories_comparison(baseline_df, sae_df)

    # 6. Visualizzazioni (multi-plot)
    print(f"\n[6] Creazione visualizzazioni...")
    plot_path = comparator.visualize_comparison(overlap_results, score_comparison, method_agreement)

    # 6b. Istogramma dedicato dei batteri comuni
    print(f"\n[6b] Istogramma batteri comuni...")
    common_hist_path = comparator.plot_common_bacteria_histogram(score_comparison, top_n=top_k)

    # 7. Salvataggio
    print(f"\n[7] Salvataggio risultati...")
    file_paths = comparator.save_results(overlap_results, score_comparison, method_agreement, category_comparison)

    # Stampa risultati
    print("\n" + "=" * 70)
    print("RISULTATI META-CONFRONTO:")
    print("=" * 70)

    print(f"\nOVERLAP ANALYSIS (Top {top_k}):")
    print(f"   Batteri comuni: {overlap_results['overlap_count']} ({overlap_results['overlap_percentage']:.1f}%)")
    print(f"   Solo Baseline: {overlap_results['baseline_unique']}")
    print(f"   Solo SAE: {overlap_results['sae_unique']}")

    if not np.isnan(correlation):
        print(f"\nCORRELAZIONE SCORES:")
        print(f"   Correlazione: {correlation:.3f} (p={p_value:.3f})")
        if correlation > 0.5:
            print("   Buona concordanza tra gli approcci")
        elif correlation > 0.2:
            print("    Concordanza moderata")
        else:
            print("   Bassa concordanza")

    if overlap_results['common_bacteria']:
        print(f"\nTOP BATTERI COMUNI:")
        common_detailed = score_comparison[score_comparison['In_Both']].head(10)
        for i, (_, row) in enumerate(common_detailed.iterrows(), 1):
            print(f"  {i}. {row['Batterio'][:30]:<30} | "
                  f"Base: {row['Baseline_Score']:.3f} | "
                  f"SAE: {row['SAE_Score']:.3f}")

    if method_agreement:
        print(f"\nACCORDO TRA METODI:")
        for method, data in method_agreement.items():
            print(f"  {method.upper()}: {data['agreement_rate']:.1f}% agreement "
                  f"({data['common_count']} comuni)")

    print(f"\n  Grafico multi-plot: {plot_path}")
    print(f"  Istogramma batteri comuni: {common_hist_path}")
    print(f"\n File salvati in: {comparator.output_dir}")

    return {
        'overlap_results': overlap_results,
        'score_comparison': score_comparison,
        'method_agreement': method_agreement,
        'file_paths': file_paths,
        'plot_path': plot_path,
        'common_hist_path': common_hist_path
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Meta-confronto Baseline vs SAE+RF')
    parser.add_argument('--baseline', default=r"MicroBioma_Domenico_Roberto\explainability\explainability_baseline\results_integrated_comparison\biomarcatori_consenso_finale.csv",
                        help='Path al file consenso Baseline (es: biomarcatori_consenso_finale.csv)')
    parser.add_argument('--sae', default=r"MicroBioma_Domenico_Roberto\explainability\explainability_sae+rf\results_sae_integrated_comparison\sae_biomarcatori_consenso_finale.csv",
                        help='Path al file consenso SAE (es: sae_biomarcatori_consenso_finale.csv)')
    parser.add_argument('--top_k', type=int, default=100,
                        help='Numero di top batteri da considerare per overlap e istogramma')

    args = parser.parse_args()

    try:
        results = run_meta_comparison(args.baseline, args.sae, args.top_k)

        if results:
            print("\nMeta-confronto completato con successo!")
        else:
            print("\nErrore durante il meta-confronto")

    except Exception as e:
        print(f"\n Errore: {e}")
        import traceback

        traceback.print_exc()