"""
Confronto Integrato - Explainability Microbioma
Analisi comparativa tra Gini Importance, Permutation Importance e Fold Change Analysis
per identificare i batteri più affidabili per il cancro del colon
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, pearsonr
import logging
import os

# Configurazione logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class IntegratedExplainabilityComparison:
    """
    Classe per confronto integrato di tutti e tre i metodi di explainability
    """

    def __init__(self, output_dir="./results_integrated_comparison"):
        """
        Inizializza il comparatore integrato

        Args:
            output_dir: Directory per salvare risultati del confronto
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Inizializzato IntegratedExplainabilityComparison - Output: {output_dir}")

        # Paths ai file dei risultati (modifica se necessario)
        self.gini_files = {
            'importance': f'results_baseline_rf_explainability/baseline_rf_gini_importance_completa.csv',
            'top_bacteria': f'results_baseline_rf_explainability/baseline_rf_top_batteri_discriminanti.csv',
            'performance': f'results_baseline_rf_explainability/baseline_rf_performance.csv'
        }

        self.perm_files = {
            'importance': f'results_permutation_importance/permutation_importance_completa.csv',
            'critical_bacteria': f'results_permutation_importance/batteri_critici_permutation.csv',
            'statistics': f'results_permutation_importance/permutation_statistics.csv'
        }

        self.fc_files = {
            'analysis': f'results_fold_change_analysis/fold_change_analysis_completa.csv',
            'biomarkers': f'results_fold_change_analysis/candidati_biomarcatori.csv',
            'summary': f'results_fold_change_analysis/fold_change_summary.csv'
        }

    def load_all_results(self):
        """
        Carica tutti i risultati dalle tre analisi

        Returns:
            dict: Dizionario con tutti i risultati caricati
        """
        logger.info("Caricamento risultati da tutte e tre le analisi...")

        results = {}

        # Carica risultati Gini Importance
        try:
            results['gini_importance'] = pd.read_csv(self.gini_files['importance'])
            results['gini_top'] = pd.read_csv(self.gini_files['top_bacteria'])
            logger.info(f"Gini Importance caricato: {len(results['gini_importance'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File Gini non trovato: {e}")
            return None

        # Carica risultati Permutation Importance
        try:
            results['perm_importance'] = pd.read_csv(self.perm_files['importance'])
            results['perm_critical'] = pd.read_csv(self.perm_files['critical_bacteria'])
            logger.info(f"Permutation Importance caricato: {len(results['perm_importance'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File Permutation non trovato: {e}")
            return None

        # Carica risultati Fold Change
        try:
            results['fc_analysis'] = pd.read_csv(self.fc_files['analysis'])
            results['fc_biomarkers'] = pd.read_csv(self.fc_files['biomarkers'])
            logger.info(f"Fold Change Analysis caricato: {len(results['fc_analysis'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File Fold Change non trovato: {e}")
            return None

        logger.info("Tutti i risultati caricati con successo")
        return results

    def create_unified_comparison(self, results, top_k=20):
        """
        Crea un DataFrame unificato con tutti i metodi per confronto

        Args:
            results: Risultati caricati
            top_k: Numero di top batteri da considerare per ogni metodo

        Returns:
            pandas.DataFrame: DataFrame unificato per confronto
        """
        logger.info(f"Creazione confronto unificato per top {top_k} batteri...")

        # Estrai liste di batteri da ogni metodo
        gini_data = results['gini_importance'].head(top_k)
        perm_data = results['perm_importance'].head(top_k)

        # Per Fold Change, prendi sia patogeni che significativi
        fc_significant = results['fc_analysis'][
            (results['fc_analysis']['Statistically_Significant'] == True) |
            (results['fc_analysis']['Biological_Role'].isin(['PATOGENO_CANDIDATO', 'PROTETTIVO_CANDIDATO']))
        ].head(top_k)

        # Crea set di tutti i batteri unici
        all_bacteria = set()
        all_bacteria.update(gini_data['Batterio'].tolist())
        all_bacteria.update(perm_data['Batterio'].tolist())
        all_bacteria.update(fc_significant['Batterio'].tolist())

        logger.info(f"Batteri unici identificati: {len(all_bacteria)}")

        # Crea DataFrame unificato
        comparison_data = []

        for bacterium in all_bacteria:
            # Dati Gini
            gini_row = gini_data[gini_data['Batterio'] == bacterium]
            gini_score = gini_row['Gini_Importance'].iloc[0] if len(gini_row) > 0 else 0
            gini_rank = gini_row['Ranking'].iloc[0] if len(gini_row) > 0 else 999

            # Dati Permutation
            perm_row = perm_data[perm_data['Batterio'] == bacterium]
            perm_score = perm_row['Permutation_Importance_Mean'].iloc[0] if len(perm_row) > 0 else 0
            perm_rank = perm_row['Ranking'].iloc[0] if len(perm_row) > 0 else 999
            perm_reliability = perm_row['Affidabilita'].iloc[0] if len(perm_row) > 0 else 'NON_PRESENTE'

            # Dati Fold Change
            fc_row = results['fc_analysis'][results['fc_analysis']['Batterio'] == bacterium]
            fc_value = fc_row['Fold_Change'].iloc[0] if len(fc_row) > 0 else 1.0
            fc_pvalue = fc_row['T_Test_P_Value'].iloc[0] if len(fc_row) > 0 else 1.0
            fc_role = fc_row['Biological_Role'].iloc[0] if len(fc_row) > 0 else 'NON_PRESENTE'
            fc_significant = fc_row['Statistically_Significant'].iloc[0] if len(fc_row) > 0 else False

            # Determina presenza nei metodi
            in_gini_top = bacterium in gini_data['Batterio'].values
            in_perm_top = bacterium in perm_data['Batterio'].values
            in_fc_significant = fc_significant

            # Calcola score di consenso
            consensus_score = self._calculate_consensus_score(
                gini_score, perm_score, fc_value, fc_pvalue,
                in_gini_top, in_perm_top, in_fc_significant
            )

            # Determina categoria di consenso
            consensus_category = self._determine_consensus_category(
                in_gini_top, in_perm_top, in_fc_significant, fc_role
            )

            comparison_data.append({
                'Batterio': bacterium,
                'Gini_Score': gini_score,
                'Gini_Rank': gini_rank,
                'Permutation_Score': perm_score,
                'Permutation_Rank': perm_rank,
                'Permutation_Reliability': perm_reliability,
                'Fold_Change': fc_value,
                'FC_P_Value': fc_pvalue,
                'FC_Biological_Role': fc_role,
                'In_Gini_Top': in_gini_top,
                'In_Permutation_Top': in_perm_top,
                'In_FC_Significant': in_fc_significant,
                'Consensus_Score': consensus_score,
                'Consensus_Category': consensus_category,
                'Methods_Count': sum([in_gini_top, in_perm_top, in_fc_significant])
            })

        # Crea DataFrame e ordina per consensus score
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Consensus_Score', ascending=False)
        comparison_df.reset_index(drop=True, inplace=True)

        # Aggiungi ranking finale
        comparison_df['Final_Ranking'] = range(1, len(comparison_df) + 1)

        logger.info(f"DataFrame unificato creato con {len(comparison_df)} batteri")

        return comparison_df

    def _calculate_consensus_score(self, gini_score, perm_score, fc_value, fc_pvalue,
                                 in_gini, in_perm, in_fc):
        """
        Calcola un score di consenso basato su tutti i metodi
        """
        score = 0

        # Contributo Gini (normalizzato)
        if in_gini:
            score += min(gini_score * 1000, 1.0)  # Normalizza per evitare dominanza

        # Contributo Permutation
        if in_perm:
            score += min(max(perm_score, 0) * 100, 1.0)  # Solo valori positivi

        # Contributo Fold Change (basato su significatività e magnitudo)
        if in_fc and fc_pvalue < 0.05:
            if fc_value > 1:
                fc_contribution = min(np.log2(fc_value) / 10, 1.0)  # Log scale per valori alti
            else:
                fc_contribution = min(np.log2(1/fc_value) / 10, 1.0)  # Per valori < 1
            score += fc_contribution

        # Bonus per consenso tra metodi
        methods_agreement = sum([in_gini, in_perm, in_fc])
        if methods_agreement >= 2:
            score *= (1 + methods_agreement * 0.5)  # Boost per consenso

        return score

    def _determine_consensus_category(self, in_gini, in_perm, in_fc, fc_role):
        """
        Determina la categoria di consenso del batterio
        """
        methods_count = sum([in_gini, in_perm, in_fc])

        if methods_count == 3:
            if fc_role == 'PATOGENO_CANDIDATO':
                return 'CONSENSO_PATOGENO'
            elif fc_role == 'PROTETTIVO_CANDIDATO':
                return 'CONSENSO_PROTETTIVO'
            else:
                return 'CONSENSO_NEUTRO'
        elif methods_count == 2:
            return 'CONSENSO_PARZIALE'
        elif methods_count == 1:
            if in_gini:
                return 'SOLO_GINI'
            elif in_perm:
                return 'SOLO_PERMUTATION'
            elif in_fc:
                return 'SOLO_FOLD_CHANGE'
        else:
            return 'NESSUN_CONSENSO'

    def analyze_methods_correlation(self, comparison_df):
        """
        Analizza la correlazione tra i diversi metodi

        Args:
            comparison_df: DataFrame unificato

        Returns:
            dict: Risultati delle correlazioni
        """
        logger.info("Analisi correlazioni tra metodi...")

        # Filtra batteri presenti in più metodi per correlazioni
        multi_method = comparison_df[comparison_df['Methods_Count'] >= 2].copy()

        correlations = {}

        if len(multi_method) > 5:  # Almeno 5 punti per correlazione significativa
            # Correlazione Gini vs Permutation
            gini_perm_data = multi_method[
                (multi_method['In_Gini_Top']) & (multi_method['In_Permutation_Top'])
            ]

            if len(gini_perm_data) > 3:
                corr_gp, p_gp = spearmanr(gini_perm_data['Gini_Score'],
                                         gini_perm_data['Permutation_Score'])
                correlations['gini_permutation'] = {'correlation': corr_gp, 'p_value': p_gp}

            # Correlazione con Fold Change (usando log scale per FC estremi)
            fc_data = multi_method[multi_method['In_FC_Significant']].copy()
            if len(fc_data) > 3:
                fc_data['Log_FC'] = np.log2(fc_data['Fold_Change'].clip(lower=1e-10))

                # Gini vs FC
                gini_fc_data = fc_data[fc_data['In_Gini_Top']]
                if len(gini_fc_data) > 3:
                    corr_gf, p_gf = spearmanr(gini_fc_data['Gini_Score'],
                                             gini_fc_data['Log_FC'])
                    correlations['gini_foldchange'] = {'correlation': corr_gf, 'p_value': p_gf}

                # Permutation vs FC
                perm_fc_data = fc_data[fc_data['In_Permutation_Top']]
                if len(perm_fc_data) > 3:
                    corr_pf, p_pf = spearmanr(perm_fc_data['Permutation_Score'],
                                             perm_fc_data['Log_FC'])
                    correlations['permutation_foldchange'] = {'correlation': corr_pf, 'p_value': p_pf}

        # Analisi overlap
        overlap_analysis = {
            'gini_permutation': len(comparison_df[
                (comparison_df['In_Gini_Top']) & (comparison_df['In_Permutation_Top'])
            ]),
            'gini_foldchange': len(comparison_df[
                (comparison_df['In_Gini_Top']) & (comparison_df['In_FC_Significant'])
            ]),
            'permutation_foldchange': len(comparison_df[
                (comparison_df['In_Permutation_Top']) & (comparison_df['In_FC_Significant'])
            ]),
            'all_three': len(comparison_df[comparison_df['Methods_Count'] == 3])
        }

        logger.info(f"Overlap analysis: {overlap_analysis}")

        return {
            'correlations': correlations,
            'overlap': overlap_analysis,
            'multi_method_bacteria': len(multi_method)
        }

    def identify_consensus_biomarkers(self, comparison_df, min_methods=2):
        """
        Identifica biomarcatori con consenso tra metodi

        Args:
            comparison_df: DataFrame unificato
            min_methods: Numero minimo di metodi che devono concordare

        Returns:
            pandas.DataFrame: Biomarcatori di consenso
        """
        logger.info(f"Identificazione biomarcatori con consenso (min {min_methods} metodi)...")

        # Filtra per consenso
        consensus_biomarkers = comparison_df[
            comparison_df['Methods_Count'] >= min_methods
        ].copy()

        # Ordina per score di consenso
        consensus_biomarkers = consensus_biomarkers.sort_values('Consensus_Score', ascending=False)

        # Aggiungi interpretazione integrata
        consensus_biomarkers['Interpretazione_Integrata'] = consensus_biomarkers.apply(
            self._generate_integrated_interpretation, axis=1
        )

        # Aggiungi livello di evidenza
        consensus_biomarkers['Livello_Evidenza'] = consensus_biomarkers.apply(
            self._assess_evidence_level, axis=1
        )

        logger.info(f"Biomarcatori di consenso identificati: {len(consensus_biomarkers)}")

        # Statistiche per categoria
        if len(consensus_biomarkers) > 0:
            consensus_stats = consensus_biomarkers['Consensus_Category'].value_counts()
            logger.info(f"Distribuzione categorie consenso: {dict(consensus_stats)}")

        return consensus_biomarkers

    def _generate_integrated_interpretation(self, row):
        """
        Genera interpretazione integrata basata su tutti i metodi
        """
        bacterium = row['Batterio']
        methods = []

        interpretation = f"BATTERIO: {bacterium}\n"

        # Contributi dei singoli metodi
        if row['In_Gini_Top']:
            methods.append(f"Gini Importance (rank {row['Gini_Rank']})")

        if row['In_Permutation_Top']:
            reliability = row['Permutation_Reliability']
            methods.append(f"Permutation Importance (rank {row['Permutation_Rank']}, {reliability} affidabilità)")

        if row['In_FC_Significant']:
            fc_val = row['Fold_Change']
            role = row['FC_Biological_Role']
            if fc_val > 1:
                methods.append(f"Fold Change ({fc_val:.1f}x più abbondante in Cancer, {role})")
            else:
                methods.append(f"Fold Change ({1/fc_val:.1f}x meno abbondante in Cancer, {role})")

        interpretation += "EVIDENZE: " + " | ".join(methods)

        # Interpretazione finale
        if row['Consensus_Category'] == 'CONSENSO_PATOGENO':
            interpretation += "\nCONCLUSIONE: Forte candidato biomarcatore patogeno per cancro del colon"
        elif row['Consensus_Category'] == 'CONSENSO_PROTETTIVO':
            interpretation += "\nCONCLUSIONE: Candidato biomarcatore protettivo per cancro del colon"
        elif row['Consensus_Category'] == 'CONSENSO_PARZIALE':
            interpretation += "\nCONCLUSIONE: Biomarcatore promettente ma richiede validazione aggiuntiva"
        else:
            interpretation += "\nCONCLUSIONE: Evidenze contrastanti, necessaria investigazione approfondita"

        return interpretation

    def _assess_evidence_level(self, row):
        """
        Valuta il livello di evidenza per il biomarcatore
        """
        score = 0

        # Punti per presenza in metodi
        if row['In_Gini_Top']:
            score += 1
        if row['In_Permutation_Top']:
            score += 1
        if row['In_FC_Significant']:
            score += 1

        # Bonus per affidabilità permutation
        if row['Permutation_Reliability'] == 'ALTA':
            score += 0.5

        # Bonus per significatività FC
        if row['FC_P_Value'] < 0.001:
            score += 0.5

        # Classificazione
        if score >= 3.5:
            return 'EVIDENZA_FORTE'
        elif score >= 2.5:
            return 'EVIDENZA_MODERATA'
        elif score >= 1.5:
            return 'EVIDENZA_DEBOLE'
        else:
            return 'EVIDENZA_INSUFFICIENTE'

    def visualize_integrated_comparison(self, comparison_df, correlation_results, save_plot=True):
        """
        Crea visualizzazioni per il confronto integrato
        """
        logger.info("Creazione visualizzazioni confronto integrato...")

        # Configura matplotlib
        import matplotlib
        matplotlib.use('Agg')

        # Crea figure complessa con 6 subplot
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Plot 1: Overlap tra metodi (Venn-like)
        ax1 = fig.add_subplot(gs[0, 0])
        overlap_data = correlation_results['overlap']
        categories = ['Solo\nGini', 'Solo\nPerm', 'Solo\nFC', 'Gini+Perm', 'Gini+FC', 'Perm+FC', 'Tutti e 3']

        # Calcola valori per ogni categoria
        solo_gini = len(comparison_df[(comparison_df['In_Gini_Top']) &
                                    (~comparison_df['In_Permutation_Top']) &
                                    (~comparison_df['In_FC_Significant'])])
        solo_perm = len(comparison_df[(~comparison_df['In_Gini_Top']) &
                                    (comparison_df['In_Permutation_Top']) &
                                    (~comparison_df['In_FC_Significant'])])
        solo_fc = len(comparison_df[(~comparison_df['In_Gini_Top']) &
                                  (~comparison_df['In_Permutation_Top']) &
                                  (comparison_df['In_FC_Significant'])])

        values = [solo_gini, solo_perm, solo_fc,
                 overlap_data['gini_permutation'] - overlap_data['all_three'],
                 overlap_data['gini_foldchange'] - overlap_data['all_three'],
                 overlap_data['permutation_foldchange'] - overlap_data['all_three'],
                 overlap_data['all_three']]

        colors = ['lightblue', 'lightcoral', 'lightgreen', 'orange', 'purple', 'brown', 'red']
        bars = ax1.bar(range(len(categories)), values, color=colors)
        ax1.set_xticks(range(len(categories)))
        ax1.set_xticklabels(categories, rotation=45, ha='right')
        ax1.set_title('Overlap tra Metodi di Explainability')
        ax1.set_ylabel('Numero di Batteri')

        # Aggiungi valori sopra le barre
        for bar, value in zip(bars, values):
            if value > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(value), ha='center', va='bottom')

        # Plot 2: Distribuzione categorie consenso
        ax2 = fig.add_subplot(gs[0, 1])
        consensus_counts = comparison_df['Consensus_Category'].value_counts()
        wedges, texts, autotexts = ax2.pie(consensus_counts.values, labels=consensus_counts.index,
                                          autopct='%1.1f%%', startangle=90)
        ax2.set_title('Distribuzione Categorie di Consenso')

        # Plot 3: Score di consenso vs numero metodi
        ax3 = fig.add_subplot(gs[0, 2])
        for methods_count in [1, 2, 3]:
            subset = comparison_df[comparison_df['Methods_Count'] == methods_count]
            ax3.scatter(subset['Methods_Count'], subset['Consensus_Score'],
                       alpha=0.6, label=f'{methods_count} metodi', s=50)

        ax3.set_xlabel('Numero di Metodi')
        ax3.set_ylabel('Consensus Score')
        ax3.set_title('Score di Consenso vs Numero Metodi')
        ax3.legend()
        ax3.grid(alpha=0.3)

        # Plot 4: Top 15 biomarcatori per consensus score
        ax4 = fig.add_subplot(gs[1, :])
        top_consensus = comparison_df.head(15)
        bacteria_names = [name[:20] + '...' if len(name) > 20 else name for name in top_consensus['Batterio']]
        consensus_scores = top_consensus['Consensus_Score']

        # Colori basati su categoria
        category_colors = {
            'CONSENSO_PATOGENO': 'red',
            'CONSENSO_PROTETTIVO': 'blue',
            'CONSENSO_NEUTRO': 'orange',
            'CONSENSO_PARZIALE': 'purple',
            'SOLO_GINI': 'lightblue',
            'SOLO_PERMUTATION': 'lightcoral',
            'SOLO_FOLD_CHANGE': 'lightgreen'
        }

        bar_colors = [category_colors.get(cat, 'gray') for cat in top_consensus['Consensus_Category']]

        bars = ax4.bar(range(len(bacteria_names)), consensus_scores, color=bar_colors, alpha=0.8)
        ax4.set_xticks(range(len(bacteria_names)))
        ax4.set_xticklabels(bacteria_names, rotation=45, ha='right')
        ax4.set_title('Top 15 Biomarcatori per Consensus Score')
        ax4.set_ylabel('Consensus Score')
        ax4.grid(axis='y', alpha=0.3)

        # Plot 5: Heatmap correlazioni (se disponibili)
        ax5 = fig.add_subplot(gs[2, 0])
        if correlation_results['correlations']:
            corr_data = []
            methods = []
            for key, val in correlation_results['correlations'].items():
                methods.append(key.replace('_', ' vs '))
                corr_data.append([val['correlation']])

            if corr_data:
                im = ax5.imshow(corr_data, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
                ax5.set_yticks(range(len(methods)))
                ax5.set_yticklabels(methods)
                ax5.set_xticks([0])
                ax5.set_xticklabels(['Correlazione'])
                ax5.set_title('Correlazioni tra Metodi')

                # Aggiungi valori numerici
                for i, corr in enumerate([val['correlation'] for val in correlation_results['correlations'].values()]):
                    ax5.text(0, i, f'{corr:.3f}', ha='center', va='center',
                            color='white' if abs(corr) > 0.5 else 'black')
        else:
            ax5.text(0.5, 0.5, 'Correlazioni\nnon disponibili', ha='center', va='center',
                    transform=ax5.transAxes)
            ax5.set_title('Correlazioni tra Metodi')

        # Plot 6: Ranking comparison per top batteri
        ax6 = fig.add_subplot(gs[2, 1:])
        multi_method = comparison_df[comparison_df['Methods_Count'] >= 2].head(10)

        if len(multi_method) > 0:
            x_pos = np.arange(len(multi_method))
            width = 0.25

            # CORREZIONE: Gestisci valori None nei ranking
            gini_ranks = []
            perm_ranks = []
            fc_scores = []

            for _, row in multi_method.iterrows():
                # Gini ranks - converti None in valore alto
                gini_rank = row['Gini_Rank']
                if gini_rank is None or pd.isna(gini_rank) or gini_rank >= 999:
                    gini_ranks.append(None)
                else:
                    gini_ranks.append(int(gini_rank))

                # Perm ranks - converti None in valore alto
                perm_rank = row['Permutation_Rank']
                if perm_rank is None or pd.isna(perm_rank) or perm_rank >= 999:
                    perm_ranks.append(None)
                else:
                    perm_ranks.append(int(perm_rank))

                # FC scores - usa -log10(p-value) come proxy
                fc_pval = row['FC_P_Value']
                if fc_pval is None or pd.isna(fc_pval) or fc_pval <= 0:
                    fc_scores.append(0)
                else:
                    fc_scores.append(-np.log10(fc_pval))

            # Plot solo se abbiamo dati validi
            bacteria_short = [name[:15] for name in multi_method['Batterio']]

            # Filtra posizioni con almeno un valore valido
            valid_positions = []
            valid_bacteria = []
            valid_gini = []
            valid_perm = []
            valid_fc = []

            for i, (g, p, f, name) in enumerate(zip(gini_ranks, perm_ranks, fc_scores, bacteria_short)):
                if g is not None or p is not None or f > 0:
                    valid_positions.append(i)
                    valid_bacteria.append(name)
                    valid_gini.append(g if g is not None else 0)
                    valid_perm.append(p if p is not None else 0)
                    valid_fc.append(f)

            if valid_positions:
                x_valid = np.arange(len(valid_positions))

                ax6.bar(x_valid - width, valid_gini, width, label='Gini Ranking', alpha=0.8)
                ax6.bar(x_valid, valid_perm, width, label='Permutation Ranking', alpha=0.8)
                ax6.bar(x_valid + width, valid_fc, width, label='FC -log10(p-val)', alpha=0.8)

                ax6.set_xticks(x_valid)
                ax6.set_xticklabels(valid_bacteria, rotation=45, ha='right')
                ax6.set_title('Confronto Rankings per Batteri Multi-Metodo')
                ax6.legend()
                ax6.set_ylabel('Ranking / Score')
                ax6.grid(axis='y', alpha=0.3)
            else:
                ax6.text(0.5, 0.5, 'Dati insufficienti\nper confronto ranking',
                        ha='center', va='center', transform=ax6.transAxes)
                ax6.set_title('Confronto Rankings')
        else:
            ax6.text(0.5, 0.5, 'Nessun batterio\ncon metodi multipli',
                    ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Confronto Rankings')

        plt.tight_layout()

        # Salva plot
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'integrated_explainability_comparison.png')
            try:
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot integrato salvato: {plot_path}")
            except Exception as e:
                logger.warning(f"Errore nel salvare plot: {e}")

        plt.close(fig)
        logger.info("Visualizzazioni integrate create con successo")

    def save_integrated_results(self, comparison_df, consensus_biomarkers, correlation_results):
        """
        Salva tutti i risultati del confronto integrato
        """
        logger.info("Salvataggio risultati confronto integrato...")

        # 1. Confronto completo
        comparison_path = os.path.join(self.output_dir, 'confronto_integrato_completo.csv')
        comparison_df.to_csv(comparison_path, index=False)

        # 2. Biomarcatori di consenso
        consensus_path = os.path.join(self.output_dir, 'biomarcatori_consenso_finale.csv')
        consensus_biomarkers.to_csv(consensus_path, index=False)

        # 3. Report riassuntivo
        summary_data = []

        # Statistiche generali
        total_bacteria = len(comparison_df)
        consensus_count = len(consensus_biomarkers)

        summary_data.extend([
            {'Metrica': 'Batteri_Totali_Analizzati', 'Valore': total_bacteria},
            {'Metrica': 'Biomarcatori_Consenso', 'Valore': consensus_count},
            {'Metrica': 'Percentuale_Consenso', 'Valore': consensus_count/total_bacteria*100 if total_bacteria > 0 else 0}
        ])

        # Overlap tra metodi
        for key, value in correlation_results['overlap'].items():
            summary_data.append({'Metrica': f'Overlap_{key}', 'Valore': value})

        # Correlazioni
        for key, value in correlation_results['correlations'].items():
            summary_data.append({'Metrica': f'Correlazione_{key}', 'Valore': value['correlation']})
            summary_data.append({'Metrica': f'P_Value_{key}', 'Valore': value['p_value']})

        # Distribuzione categorie
        for category, count in comparison_df['Consensus_Category'].value_counts().items():
            summary_data.append({'Metrica': f'Categoria_{category}', 'Valore': count})

        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(self.output_dir, 'riassunto_confronto_integrato.csv')
        summary_df.to_csv(summary_path, index=False)

        logger.info(f"Risultati salvati in:")
        logger.info(f"  - Confronto completo: {comparison_path}")
        logger.info(f"  - Biomarcatori consenso: {consensus_path}")
        logger.info(f"  - Riassunto: {summary_path}")

        return {
            'comparison_file': comparison_path,
            'consensus_file': consensus_path,
            'summary_file': summary_path
        }


def run_integrated_explainability_comparison():
    """
    Funzione principale per eseguire il confronto integrato di tutti e tre i metodi

    Returns:
        dict: Risultati completi del confronto integrato
    """
    print("=" * 90)
    print("CONFRONTO INTEGRATO - EXPLAINABILITY MICROBIOMA CANCRO DEL COLON")
    print("Metodi: Gini Importance + Permutation Importance + Fold Change Analysis")
    print("=" * 90)

    # Inizializza comparatore
    comparator = IntegratedExplainabilityComparison()

    # 1. Carica tutti i risultati
    print("\n[1] Caricamento risultati dalle tre analisi...")
    results = comparator.load_all_results()

    if results is None:
        print(" ERRORE: Impossibile caricare tutti i risultati necessari.")
        print("Assicurati di aver eseguito tutte e tre le analisi:")
        print("  - Gini Importance (baseline_rf_*.csv)")
        print("  - Permutation Importance (permutation_*.csv)")
        print("  - Fold Change Analysis (fold_change_*.csv)")
        return None

    # 2. Crea confronto unificato
    print("\n[2] Creazione confronto unificato...")
    comparison_df = comparator.create_unified_comparison(results, top_k=20)

    # 3. Analizza correlazioni tra metodi
    print("\n[3] Analisi correlazioni e overlap tra metodi...")
    correlation_results = comparator.analyze_methods_correlation(comparison_df)

    # 4. Identifica biomarcatori di consenso
    print("\n[4] Identificazione biomarcatori con consenso...")
    consensus_biomarkers = comparator.identify_consensus_biomarkers(comparison_df, min_methods=2)

    # 5. Visualizza risultati integrati
    print("\n[5] Creazione visualizzazioni integrate...")
    comparator.visualize_integrated_comparison(comparison_df, correlation_results, save_plot=True)

    # 6. Salva risultati
    print("\n[6] Salvataggio risultati confronto integrato...")
    file_paths = comparator.save_integrated_results(comparison_df, consensus_biomarkers, correlation_results)

    # Stampa risultati principali
    print("\n" + "=" * 90)
    print("RISULTATI FINALI - CONFRONTO INTEGRATO:")
    print("=" * 90)

    # Statistiche overlap
    overlap = correlation_results['overlap']
    total_unique = len(comparison_df)

    print(f"\nSTATISTICHE OVERLAP TRA METODI:")
    print(f"  - Batteri unici identificati: {total_unique}")
    print(f"  - Consenso tutti e 3 metodi: {overlap['all_three']}")
    print(f"  - Gini + Permutation: {overlap['gini_permutation']}")
    print(f"  - Gini + Fold Change: {overlap['gini_foldchange']}")
    print(f"  - Permutation + Fold Change: {overlap['permutation_foldchange']}")

    # Correlazioni
    if correlation_results['correlations']:
        print(f"\nCORRELAZIONI TRA METODI:")
        for method_pair, corr_data in correlation_results['correlations'].items():
            print(f"  - {method_pair.replace('_', ' vs ').title()}: {corr_data['correlation']:.3f} "
                  f"(p={corr_data['p_value']:.3f})")

    # Biomarcatori più affidabili
    print(f"\nTOP 10 BIOMARCATORI PIÙ AFFIDABILI (CONSENSUS):")
    for i, (_, row) in enumerate(consensus_biomarkers.head(10).iterrows(), 1):
        methods_indicators = []
        if row['In_Gini_Top']: methods_indicators.append("G")
        if row['In_Permutation_Top']: methods_indicators.append("P")
        if row['In_FC_Significant']: methods_indicators.append("FC")

        methods_str = "+".join(methods_indicators)

        print(f"{i:2d}. {row['Batterio']:<25} | "
              f"Score: {row['Consensus_Score']:.3f} | "
              f"Metodi: [{methods_str}] | "
              f"Cat: {row['Consensus_Category']}")

    # Evidenze più forti
    strong_evidence = consensus_biomarkers[
        consensus_biomarkers['Livello_Evidenza'] == 'EVIDENZA_FORTE'
    ]

    if len(strong_evidence) > 0:
        print(f"\nBIOMARCATORI CON EVIDENZA FORTE:")
        for _, row in strong_evidence.iterrows():
            print(f"  • {row['Batterio']} ({row['Consensus_Category']})")
    else:
        print(f"\nNessun biomarcatore con evidenza forte identificato.")
        print("Considera criteri meno stringenti o investigazione dei risultati.")

    # Raccomandazioni finali
    print(f"\n RACCOMANDAZIONI FINALI:")

    if overlap['all_three'] > 0:
        print(f"1.  ALTA FIDUCIA: {overlap['all_three']} batteri identificati da tutti e 3 metodi")
        print("   → Candidati ottimali per validazione sperimentale")

    if len(consensus_biomarkers) > overlap['all_three']:
        partial_consensus = len(consensus_biomarkers) - overlap['all_three']
        print(f"2. ️  MEDIA FIDUCIA: {partial_consensus} batteri con consenso parziale")
        print("   → Richiedono validazione aggiuntiva")

    if correlation_results['correlations']:
        avg_correlation = np.mean([v['correlation'] for v in correlation_results['correlations'].values() if not np.isnan(v['correlation'])])
        if avg_correlation > 0.5:
            print(f"3.  COERENZA METODI: Correlazione media {avg_correlation:.2f}")
            print("    I metodi sono largamente concordanti")
        else:
            print(f"3.   COERENZA LIMITATA: Correlazione media {avg_correlation:.2f}")
            print("    Investigare cause delle discrepanze")

    print(f"\n Risultati salvati in: {comparator.output_dir}")

    return {
        'comparison_dataframe': comparison_df,
        'consensus_biomarkers': consensus_biomarkers,
        'correlation_results': correlation_results,
        'file_paths': file_paths,
        'comparator': comparator
    }


# Script principale
if __name__ == "__main__":
    try:
        print("🔬 Avvio confronto integrato explainability...")

        # Esegui confronto completo
        results = run_integrated_explainability_comparison()

        if results is not None:
            print(f"\n Confronto integrato completato con successo!")
            print(f" File generati:")
            for file_type, file_path in results['file_paths'].items():
                print(f"   - {file_type}: {file_path}")

    except Exception as e:
        print(f" ERRORE durante il confronto integrato: {e}")
        logger.error(f"Errore completo: {e}")

