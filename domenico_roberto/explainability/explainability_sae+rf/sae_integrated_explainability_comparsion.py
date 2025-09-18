"""
Confronto Integrato SAE+RF - Explainability Microbioma
Analisi comparativa tra Gini Importance, Permutation Importance e Fold Change Analysis
per SAE + Random Forest nel cancro del colon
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


class SAEIntegratedExplainabilityComparison:
    """
    Classe per confronto integrato di tutti e tre i metodi SAE+RF
    """

    def __init__(self, output_dir="./results_sae_integrated_comparison"):
        """
        Inizializza il comparatore integrato SAE

        Args:
            output_dir: Directory per salvare risultati del confronto
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Inizializzato SAE IntegratedExplainabilityComparison - Output: {output_dir}")

        # Paths ai file dei risultati SAE (aggiorna con i tuoi path)
        self.gini_files = {
            'latent_importance': 'results_sae_gini/sae_latent_gini_importance.csv',
            'bacterial_importance': 'results_sae_gini/sae_bacterial_gini_importance.csv',
            'performance': 'results_sae_gini/sae_gini_performance.csv'
        }

        self.perm_files = {
            'latent_importance': 'results_sae_permutation/sae_latent_permutation_importance.csv',
            'bacterial_importance': 'results_sae_permutation/sae_bacterial_permutation_importance.csv',
            'performance': 'results_sae_permutation/sae_permutation_performance.csv'
        }

        self.fc_files = {
            'analysis': 'results_sae_foldchange/sae_fold_change_completo.csv',
            'top_bacteria': 'results_sae_foldchange/sae_top_fold_change.csv',
            'statistics': 'results_sae_foldchange/sae_fold_change_statistics.csv'
        }

    def load_all_sae_results(self):
        """
        Carica tutti i risultati dalle tre analisi SAE

        Returns:
            dict: Dizionario con tutti i risultati caricati
        """
        logger.info("Caricamento risultati da tutte e tre le analisi SAE...")

        results = {}

        # Carica risultati Gini Importance SAE
        try:
            results['gini_bacterial'] = pd.read_csv(self.gini_files['bacterial_importance'])
            results['gini_latent'] = pd.read_csv(self.gini_files['latent_importance'])
            logger.info(f"SAE Gini Importance caricato: {len(results['gini_bacterial'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File SAE Gini non trovato: {e}")
            return None

        # Carica risultati Permutation Importance SAE
        try:
            results['perm_bacterial'] = pd.read_csv(self.perm_files['bacterial_importance'])
            results['perm_latent'] = pd.read_csv(self.perm_files['latent_importance'])
            logger.info(f"SAE Permutation Importance caricato: {len(results['perm_bacterial'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File SAE Permutation non trovato: {e}")
            return None

        # Carica risultati Fold Change SAE
        try:
            results['fc_analysis'] = pd.read_csv(self.fc_files['analysis'])
            results['fc_top'] = pd.read_csv(self.fc_files['top_bacteria'])
            logger.info(f"SAE Fold Change Analysis caricato: {len(results['fc_analysis'])} batteri")
        except FileNotFoundError as e:
            logger.error(f"File SAE Fold Change non trovato: {e}")
            return None

        logger.info("Tutti i risultati SAE caricati con successo")
        return results

    def create_sae_unified_comparison(self, results, top_k=20):
        """
        Crea un DataFrame unificato con tutti i metodi SAE per confronto

        Args:
            results: Risultati caricati
            top_k: Numero di top batteri da considerare per ogni metodo

        Returns:
            pandas.DataFrame: DataFrame unificato per confronto
        """
        logger.info(f"Creazione confronto unificato SAE per top {top_k} batteri...")

        # Estrai liste di batteri da ogni metodo SAE
        gini_data = results['gini_bacterial'].head(top_k)
        perm_data = results['perm_bacterial'].head(top_k)

        # Per Fold Change, prendi batteri significativi e con alto fold change
        fc_significant = results['fc_analysis'][
            (results['fc_analysis']['P_Value_Corrected'] < 0.05) |
            (results['fc_analysis']['Abs_Log2_FC'] > 1.0)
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
            # Dati Gini SAE
            gini_row = gini_data[gini_data['Batterio'] == bacterium]
            gini_score = gini_row['Gini_Mapped_Importance'].iloc[0] if len(gini_row) > 0 else 0
            gini_rank = gini_row['Ranking'].iloc[0] if len(gini_row) > 0 else 999

            # Dati Permutation SAE
            perm_row = perm_data[perm_data['Batterio'] == bacterium]
            perm_score = perm_row['Permutation_Mapped_Importance'].iloc[0] if len(perm_row) > 0 else 0
            perm_rank = perm_row['Ranking'].iloc[0] if len(perm_row) > 0 else 999
            perm_level = perm_row['Livello_Importanza'].iloc[0] if len(perm_row) > 0 else 'NON_PRESENTE'

            # Dati Fold Change SAE
            fc_row = results['fc_analysis'][results['fc_analysis']['Batterio'] == bacterium]
            fc_value = fc_row['Fold_Change'].iloc[0] if len(fc_row) > 0 else 1.0
            fc_log2 = fc_row['Log2_Fold_Change'].iloc[0] if len(fc_row) > 0 else 0.0
            fc_pvalue = fc_row['P_Value_Corrected'].iloc[0] if len(fc_row) > 0 else 1.0
            fc_direction = fc_row['Direzione'].iloc[0] if len(fc_row) > 0 else 'NEUTRO'
            fc_significant = fc_pvalue < 0.05 if not pd.isna(fc_pvalue) else False

            # Determina presenza nei metodi
            in_gini_top = bacterium in gini_data['Batterio'].values
            in_perm_top = bacterium in perm_data['Batterio'].values
            in_fc_significant = fc_significant

            # Calcola score di consenso SAE
            consensus_score = self._calculate_sae_consensus_score(
                gini_score, perm_score, fc_log2, fc_pvalue,
                in_gini_top, in_perm_top, in_fc_significant
            )

            # Determina categoria di consenso SAE
            consensus_category = self._determine_sae_consensus_category(
                in_gini_top, in_perm_top, in_fc_significant, fc_direction
            )

            comparison_data.append({
                'Batterio': bacterium,
                'SAE_Gini_Score': gini_score,
                'SAE_Gini_Rank': gini_rank,
                'SAE_Permutation_Score': perm_score,
                'SAE_Permutation_Rank': perm_rank,
                'SAE_Permutation_Level': perm_level,
                'SAE_Fold_Change': fc_value,
                'SAE_Log2_FC': fc_log2,
                'SAE_FC_P_Value': fc_pvalue,
                'SAE_FC_Direction': fc_direction,
                'In_SAE_Gini_Top': in_gini_top,
                'In_SAE_Permutation_Top': in_perm_top,
                'In_SAE_FC_Significant': in_fc_significant,
                'SAE_Consensus_Score': consensus_score,
                'SAE_Consensus_Category': consensus_category,
                'SAE_Methods_Count': sum([in_gini_top, in_perm_top, in_fc_significant])
            })

        # Crea DataFrame e ordina per consensus score
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('SAE_Consensus_Score', ascending=False)
        comparison_df.reset_index(drop=True, inplace=True)

        # Aggiungi ranking finale
        comparison_df['SAE_Final_Ranking'] = range(1, len(comparison_df) + 1)

        logger.info(f"DataFrame unificato SAE creato con {len(comparison_df)} batteri")

        return comparison_df

    def _calculate_sae_consensus_score(self, gini_score, perm_score, fc_log2, fc_pvalue,
                                     in_gini, in_perm, in_fc):
        """
        Calcola un score di consenso basato su tutti i metodi SAE
        """
        score = 0

        # Contributo Gini SAE (mappato back)
        if in_gini and gini_score > 0:
            score += min(gini_score * 10, 1.0)  # Normalizza

        # Contributo Permutation SAE (mappato back)
        if in_perm and perm_score > 0:
            score += min(perm_score * 10, 1.0)

        # Contributo Fold Change (basato su significatività e magnitudo)
        if in_fc and fc_pvalue < 0.05:
            fc_contribution = min(abs(fc_log2) / 5, 1.0)  # Normalizza log2FC
            score += fc_contribution

        # Bonus per consenso tra metodi
        methods_agreement = sum([in_gini, in_perm, in_fc])
        if methods_agreement >= 2:
            score *= (1 + methods_agreement * 0.3)  # Boost per consenso

        return score

    def _determine_sae_consensus_category(self, in_gini, in_perm, in_fc, fc_direction):
        """
        Determina la categoria di consenso del batterio per SAE
        """
        methods_count = sum([in_gini, in_perm, in_fc])

        if methods_count == 3:
            if fc_direction == 'UP_REGULATED_CANCER':
                return 'SAE_CONSENSO_PATOGENO'
            elif fc_direction == 'DOWN_REGULATED_CANCER':
                return 'SAE_CONSENSO_PROTETTIVO'
            else:
                return 'SAE_CONSENSO_NEUTRO'
        elif methods_count == 2:
            return 'SAE_CONSENSO_PARZIALE'
        elif methods_count == 1:
            if in_gini:
                return 'SAE_SOLO_GINI'
            elif in_perm:
                return 'SAE_SOLO_PERMUTATION'
            elif in_fc:
                return 'SAE_SOLO_FOLD_CHANGE'
        else:
            return 'SAE_NESSUN_CONSENSO'

    def analyze_sae_methods_correlation(self, comparison_df):
        """
        Analizza la correlazione tra i diversi metodi SAE

        Args:
            comparison_df: DataFrame unificato SAE

        Returns:
            dict: Risultati delle correlazioni SAE
        """
        logger.info("Analisi correlazioni tra metodi SAE...")

        # Filtra batteri presenti in più metodi per correlazioni
        multi_method = comparison_df[comparison_df['SAE_Methods_Count'] >= 2].copy()

        correlations = {}

        if len(multi_method) > 5:
            # Correlazione Gini vs Permutation SAE
            gini_perm_data = multi_method[
                (multi_method['In_SAE_Gini_Top']) & (multi_method['In_SAE_Permutation_Top'])
            ]

            if len(gini_perm_data) > 3:
                corr_gp, p_gp = spearmanr(gini_perm_data['SAE_Gini_Score'],
                                         gini_perm_data['SAE_Permutation_Score'])
                correlations['sae_gini_permutation'] = {'correlation': corr_gp, 'p_value': p_gp}

            # Correlazione con Fold Change
            fc_data = multi_method[multi_method['In_SAE_FC_Significant']].copy()
            if len(fc_data) > 3:
                # Gini vs FC
                gini_fc_data = fc_data[fc_data['In_SAE_Gini_Top']]
                if len(gini_fc_data) > 3:
                    corr_gf, p_gf = spearmanr(gini_fc_data['SAE_Gini_Score'],
                                             np.abs(gini_fc_data['SAE_Log2_FC']))
                    correlations['sae_gini_foldchange'] = {'correlation': corr_gf, 'p_value': p_gf}

                # Permutation vs FC
                perm_fc_data = fc_data[fc_data['In_SAE_Permutation_Top']]
                if len(perm_fc_data) > 3:
                    corr_pf, p_pf = spearmanr(perm_fc_data['SAE_Permutation_Score'],
                                             np.abs(perm_fc_data['SAE_Log2_FC']))
                    correlations['sae_permutation_foldchange'] = {'correlation': corr_pf, 'p_value': p_pf}

        # Analisi overlap SAE
        overlap_analysis = {
            'sae_gini_permutation': len(comparison_df[
                (comparison_df['In_SAE_Gini_Top']) & (comparison_df['In_SAE_Permutation_Top'])
            ]),
            'sae_gini_foldchange': len(comparison_df[
                (comparison_df['In_SAE_Gini_Top']) & (comparison_df['In_SAE_FC_Significant'])
            ]),
            'sae_permutation_foldchange': len(comparison_df[
                (comparison_df['In_SAE_Permutation_Top']) & (comparison_df['In_SAE_FC_Significant'])
            ]),
            'sae_all_three': len(comparison_df[comparison_df['SAE_Methods_Count'] == 3])
        }

        logger.info(f"SAE Overlap analysis: {overlap_analysis}")

        return {
            'correlations': correlations,
            'overlap': overlap_analysis,
            'multi_method_bacteria': len(multi_method)
        }

    def identify_sae_consensus_biomarkers(self, comparison_df, min_methods=2):
        """
        Identifica biomarcatori SAE con consenso tra metodi

        Args:
            comparison_df: DataFrame unificato SAE
            min_methods: Numero minimo di metodi che devono concordare

        Returns:
            pandas.DataFrame: Biomarcatori di consenso SAE
        """
        logger.info(f"Identificazione biomarcatori SAE con consenso (min {min_methods} metodi)...")

        # Filtra per consenso
        consensus_biomarkers = comparison_df[
            comparison_df['SAE_Methods_Count'] >= min_methods
        ].copy()

        # Ordina per score di consenso
        consensus_biomarkers = consensus_biomarkers.sort_values('SAE_Consensus_Score', ascending=False)

        # Aggiungi interpretazione integrata SAE
        consensus_biomarkers['SAE_Interpretazione_Integrata'] = consensus_biomarkers.apply(
            self._generate_sae_integrated_interpretation, axis=1
        )

        # Aggiungi livello di evidenza SAE
        consensus_biomarkers['SAE_Livello_Evidenza'] = consensus_biomarkers.apply(
            self._assess_sae_evidence_level, axis=1
        )

        logger.info(f"Biomarcatori di consenso SAE identificati: {len(consensus_biomarkers)}")

        # Statistiche per categoria
        if len(consensus_biomarkers) > 0:
            consensus_stats = consensus_biomarkers['SAE_Consensus_Category'].value_counts()
            logger.info(f"Distribuzione categorie consenso SAE: {dict(consensus_stats)}")

        return consensus_biomarkers

    def _generate_sae_integrated_interpretation(self, row):
        """
        Genera interpretazione integrata basata su tutti i metodi SAE
        """
        bacterium = row['Batterio']
        methods = []

        interpretation = f"BATTERIO (SAE): {bacterium}\n"

        # Contributi dei singoli metodi SAE
        if row['In_SAE_Gini_Top']:
            methods.append(f"SAE Gini Mapped (rank {row['SAE_Gini_Rank']})")

        if row['In_SAE_Permutation_Top']:
            level = row['SAE_Permutation_Level']
            methods.append(f"SAE Permutation Mapped (rank {row['SAE_Permutation_Rank']}, {level})")

        if row['In_SAE_FC_Significant']:
            fc_val = row['SAE_Fold_Change']
            direction = row['SAE_FC_Direction']
            if fc_val > 1:
                methods.append(f"Fold Change ({fc_val:.1f}x più abbondante in Cancer, {direction})")
            else:
                methods.append(f"Fold Change ({1/fc_val:.1f}x meno abbondante in Cancer, {direction})")

        interpretation += "EVIDENZE SAE: " + " | ".join(methods)

        # Interpretazione finale SAE
        if row['SAE_Consensus_Category'] == 'SAE_CONSENSO_PATOGENO':
            interpretation += "\nCONCLUSIONE SAE: Forte candidato biomarcatore patogeno identificato via SAE+RF"
        elif row['SAE_Consensus_Category'] == 'SAE_CONSENSO_PROTETTIVO':
            interpretation += "\nCONCLUSIONE SAE: Candidato biomarcatore protettivo identificato via SAE+RF"
        elif row['SAE_Consensus_Category'] == 'SAE_CONSENSO_PARZIALE':
            interpretation += "\nCONCLUSIONE SAE: Biomarcatore promettente secondo SAE+RF, richiede validazione"
        else:
            interpretation += "\nCONCLUSIONE SAE: Evidenze SAE contrastanti, necessaria investigazione approfondita"

        return interpretation

    def _assess_sae_evidence_level(self, row):
        """
        Valuta il livello di evidenza SAE per il biomarcatore
        """
        score = 0

        # Punti per presenza in metodi SAE
        if row['In_SAE_Gini_Top']:
            score += 1
        if row['In_SAE_Permutation_Top']:
            score += 1
        if row['In_SAE_FC_Significant']:
            score += 1

        # Bonus per livello permutation SAE
        if row['SAE_Permutation_Level'] == 'ALTA':
            score += 0.5

        # Bonus per significatività FC
        if row['SAE_FC_P_Value'] < 0.001:
            score += 0.5

        # Classificazione SAE
        if score >= 3.5:
            return 'SAE_EVIDENZA_FORTE'
        elif score >= 2.5:
            return 'SAE_EVIDENZA_MODERATA'
        elif score >= 1.5:
            return 'SAE_EVIDENZA_DEBOLE'
        else:
            return 'SAE_EVIDENZA_INSUFFICIENTE'

    def visualize_sae_integrated_comparison(self, comparison_df, correlation_results, save_plot=True):
        """
        Crea visualizzazioni per il confronto integrato SAE
        """
        logger.info("Creazione visualizzazioni confronto integrato SAE...")

        import matplotlib
        matplotlib.use('Agg')

        # Crea figure con 6 subplot
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))

        # Plot 1: Overlap tra metodi SAE
        overlap_data = correlation_results['overlap']
        categories = ['Solo\nGini', 'Solo\nPerm', 'Solo\nFC', 'Gini+Perm', 'Gini+FC', 'Perm+FC', 'Tutti e 3']

        # Calcola valori per ogni categoria SAE
        solo_gini = len(comparison_df[(comparison_df['In_SAE_Gini_Top']) &
                                    (~comparison_df['In_SAE_Permutation_Top']) &
                                    (~comparison_df['In_SAE_FC_Significant'])])
        solo_perm = len(comparison_df[(~comparison_df['In_SAE_Gini_Top']) &
                                    (comparison_df['In_SAE_Permutation_Top']) &
                                    (~comparison_df['In_SAE_FC_Significant'])])
        solo_fc = len(comparison_df[(~comparison_df['In_SAE_Gini_Top']) &
                                  (~comparison_df['In_SAE_Permutation_Top']) &
                                  (comparison_df['In_SAE_FC_Significant'])])

        values = [solo_gini, solo_perm, solo_fc,
                 overlap_data['sae_gini_permutation'] - overlap_data['sae_all_three'],
                 overlap_data['sae_gini_foldchange'] - overlap_data['sae_all_three'],
                 overlap_data['sae_permutation_foldchange'] - overlap_data['sae_all_three'],
                 overlap_data['sae_all_three']]

        colors = ['lightblue', 'lightcoral', 'lightgreen', 'orange', 'purple', 'brown', 'red']
        bars = axes[0, 0].bar(range(len(categories)), values, color=colors)
        axes[0, 0].set_xticks(range(len(categories)))
        axes[0, 0].set_xticklabels(categories, rotation=45, ha='right')
        axes[0, 0].set_title('SAE: Overlap tra Metodi di Explainability')
        axes[0, 0].set_ylabel('Numero di Batteri')

        # Aggiungi valori sopra le barre
        for bar, value in zip(bars, values):
            if value > 0:
                axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(value), ha='center', va='bottom')

        # Plot 2: Distribuzione categorie consenso SAE
        consensus_counts = comparison_df['SAE_Consensus_Category'].value_counts()
        wedges, texts, autotexts = axes[0, 1].pie(consensus_counts.values, labels=consensus_counts.index,
                                          autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('SAE: Distribuzione Categorie di Consenso')

        # Plot 3: Score di consenso vs numero metodi SAE
        for methods_count in [1, 2, 3]:
            subset = comparison_df[comparison_df['SAE_Methods_Count'] == methods_count]
            axes[0, 2].scatter(subset['SAE_Methods_Count'], subset['SAE_Consensus_Score'],
                       alpha=0.6, label=f'{methods_count} metodi', s=50)

        axes[0, 2].set_xlabel('Numero di Metodi SAE')
        axes[0, 2].set_ylabel('SAE Consensus Score')
        axes[0, 2].set_title('SAE: Score di Consenso vs Numero Metodi')
        axes[0, 2].legend()
        axes[0, 2].grid(alpha=0.3)

        # Plot 4: Top 15 biomarcatori SAE per consensus score
        top_consensus = comparison_df.head(15)
        bacteria_names = [name[:20] + '...' if len(name) > 20 else name for name in top_consensus['Batterio']]
        consensus_scores = top_consensus['SAE_Consensus_Score']

        # Colori basati su categoria SAE
        category_colors = {
            'SAE_CONSENSO_PATOGENO': 'red',
            'SAE_CONSENSO_PROTETTIVO': 'blue',
            'SAE_CONSENSO_NEUTRO': 'orange',
            'SAE_CONSENSO_PARZIALE': 'purple',
            'SAE_SOLO_GINI': 'lightblue',
            'SAE_SOLO_PERMUTATION': 'lightcoral',
            'SAE_SOLO_FOLD_CHANGE': 'lightgreen'
        }

        bar_colors = [category_colors.get(cat, 'gray') for cat in top_consensus['SAE_Consensus_Category']]

        bars = axes[1, 0].bar(range(len(bacteria_names)), consensus_scores, color=bar_colors, alpha=0.8)
        axes[1, 0].set_xticks(range(len(bacteria_names)))
        axes[1, 0].set_xticklabels(bacteria_names, rotation=45, ha='right')
        axes[1, 0].set_title('SAE: Top 15 Biomarcatori per Consensus Score')
        axes[1, 0].set_ylabel('SAE Consensus Score')
        axes[1, 0].grid(axis='y', alpha=0.3)

        # Plot 5: Heatmap correlazioni SAE
        if correlation_results['correlations']:
            corr_data = []
            methods = []
            for key, val in correlation_results['correlations'].items():
                methods.append(key.replace('sae_', '').replace('_', ' vs '))
                corr_data.append([val['correlation']])

            if corr_data:
                im = axes[1, 1].imshow(corr_data, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
                axes[1, 1].set_yticks(range(len(methods)))
                axes[1, 1].set_yticklabels(methods)
                axes[1, 1].set_xticks([0])
                axes[1, 1].set_xticklabels(['Correlazione'])
                axes[1, 1].set_title('SAE: Correlazioni tra Metodi')

                # Aggiungi valori numerici
                for i, corr in enumerate([val['correlation'] for val in correlation_results['correlations'].values()]):
                    axes[1, 1].text(0, i, f'{corr:.3f}', ha='center', va='center',
                            color='white' if abs(corr) > 0.5 else 'black')
        else:
            axes[1, 1].text(0.5, 0.5, 'SAE Correlazioni\nnon disponibili', ha='center', va='center',
                    transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('SAE: Correlazioni tra Metodi')

        # Plot 6: Ranking comparison SAE per top batteri
        multi_method = comparison_df[comparison_df['SAE_Methods_Count'] >= 2].head(10)

        if len(multi_method) > 0:
            x_pos = np.arange(len(multi_method))
            width = 0.25

            gini_ranks = []
            perm_ranks = []
            fc_scores = []

            for _, row in multi_method.iterrows():
                gini_rank = row['SAE_Gini_Rank'] if row['SAE_Gini_Rank'] < 999 else None
                perm_rank = row['SAE_Permutation_Rank'] if row['SAE_Permutation_Rank'] < 999 else None
                fc_pval = row['SAE_FC_P_Value']
                fc_score = -np.log10(fc_pval) if fc_pval > 0 and not pd.isna(fc_pval) else 0

                gini_ranks.append(gini_rank if gini_rank is not None else 0)
                perm_ranks.append(perm_rank if perm_rank is not None else 0)
                fc_scores.append(fc_score)

            bacteria_short = [name[:15] for name in multi_method['Batterio']]

            axes[1, 2].bar(x_pos - width, gini_ranks, width, label='SAE Gini Ranking', alpha=0.8)
            axes[1, 2].bar(x_pos, perm_ranks, width, label='SAE Permutation Ranking', alpha=0.8)
            axes[1, 2].bar(x_pos + width, fc_scores, width, label='FC -log10(p-val)', alpha=0.8)

            axes[1, 2].set_xticks(x_pos)
            axes[1, 2].set_xticklabels(bacteria_short, rotation=45, ha='right')
            axes[1, 2].set_title('SAE: Confronto Rankings per Batteri Multi-Metodo')
            axes[1, 2].legend()
            axes[1, 2].set_ylabel('Ranking / Score')
            axes[1, 2].grid(axis='y', alpha=0.3)
        else:
            axes[1, 2].text(0.5, 0.5, 'SAE: Dati insufficienti\nper confronto ranking',
                    ha='center', va='center', transform=axes[1, 2].transAxes)
            axes[1, 2].set_title('SAE: Confronto Rankings')

        plt.tight_layout()

        # Salva plot
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'sae_integrated_explainability_comparison.png')
            try:
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plot integrato SAE salvato: {plot_path}")
            except Exception as e:
                logger.warning(f"Errore nel salvare plot SAE: {e}")

        plt.close(fig)
        logger.info("Visualizzazioni integrate SAE create con successo")

    def save_sae_integrated_results(self, comparison_df, consensus_biomarkers, correlation_results):
        """
        Salva tutti i risultati del confronto integrato SAE
        """
        logger.info("Salvataggio risultati confronto integrato SAE...")

        # 1. Confronto completo SAE
        comparison_path = os.path.join(self.output_dir, 'sae_confronto_integrato_completo.csv')
        comparison_df.to_csv(comparison_path, index=False)

        # 2. Biomarcatori di consenso SAE
        consensus_path = os.path.join(self.output_dir, 'sae_biomarcatori_consenso_finale.csv')
        consensus_biomarkers.to_csv(consensus_path, index=False)

        # 3. Report riassuntivo SAE
        summary_data = []

        # Statistiche generali SAE
        total_bacteria = len(comparison_df)
        consensus_count = len(consensus_biomarkers)

        summary_data.extend([
            {'Metrica': 'SAE_Batteri_Totali_Analizzati', 'Valore': total_bacteria},
            {'Metrica': 'SAE_Biomarcatori_Consenso', 'Valore': consensus_count},
            {'Metrica': 'SAE_Percentuale_Consenso', 'Valore': consensus_count/total_bacteria*100 if total_bacteria > 0 else 0}
        ])

        # Overlap tra metodi SAE
        for key, value in correlation_results['overlap'].items():
            summary_data.append({'Metrica': f'SAE_Overlap_{key}', 'Valore': value})

        # Correlazioni SAE
        for key, value in correlation_results['correlations'].items():
            summary_data.append({'Metrica': f'SAE_Correlazione_{key}', 'Valore': value['correlation']})
            summary_data.append({'Metrica': f'SAE_P_Value_{key}', 'Valore': value['p_value']})

        # Distribuzione categorie SAE
        for category, count in comparison_df['SAE_Consensus_Category'].value_counts().items():
            summary_data.append({'Metrica': f'SAE_Categoria_{category}', 'Valore': count})

        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(self.output_dir, 'sae_riassunto_confronto_integrato.csv')
        summary_df.to_csv(summary_path, index=False)

        logger.info(f"Risultati SAE salvati in:")
        logger.info(f"  - Confronto completo: {comparison_path}")
        logger.info(f"  - Biomarcatori consenso: {consensus_path}")
        logger.info(f"  - Riassunto: {summary_path}")

        return {
            'comparison_file': comparison_path,
            'consensus_file': consensus_path,
            'summary_file': summary_path
        }


def run_sae_integrated_explainability_comparison():
    """
    Funzione principale per eseguire il confronto integrato SAE+RF

    Returns:
        dict: Risultati completi del confronto integrato SAE
    """
    print("=" * 90)
    print("CONFRONTO INTEGRATO SAE+RF - EXPLAINABILITY MICROBIOMA CANCRO DEL COLON")
    print("Metodi: SAE Gini Importance + SAE Permutation Importance + Fold Change Analysis")
    print("=" * 90)

    # Inizializza comparatore SAE
    comparator = SAEIntegratedExplainabilityComparison()

    # 1. Carica tutti i risultati SAE
    print("\n[1] Caricamento risultati dalle tre analisi SAE...")
    results = comparator.load_all_sae_results()

    if results is None:
        print(" ERRORE: Impossibile caricare tutti i risultati SAE necessari.")
        print("Assicurati di aver eseguito tutte e tre le analisi SAE:")
        print("  - SAE Gini Importance (sae_gini_*.csv)")
        print("  - SAE Permutation Importance (sae_permutation_*.csv)")
        print("  - SAE Fold Change Analysis (sae_fold_change_*.csv)")
        return None

    # 2. Crea confronto unificato SAE
    print("\n[2] Creazione confronto unificato SAE...")
    comparison_df = comparator.create_sae_unified_comparison(results, top_k=20)

    # 3. Analizza correlazioni tra metodi SAE
    print("\n[3] Analisi correlazioni e overlap tra metodi SAE...")
    correlation_results = comparator.analyze_sae_methods_correlation(comparison_df)

    # 4. Identifica biomarcatori di consenso SAE
    print("\n[4] Identificazione biomarcatori SAE con consenso...")
    consensus_biomarkers = comparator.identify_sae_consensus_biomarkers(comparison_df, min_methods=2)

    # 5. Visualizza risultati integrati SAE
    print("\n[5] Creazione visualizzazioni integrate SAE...")
    comparator.visualize_sae_integrated_comparison(comparison_df, correlation_results, save_plot=True)

    # 6. Salva risultati SAE
    print("\n[6] Salvataggio risultati confronto integrato SAE...")
    file_paths = comparator.save_sae_integrated_results(comparison_df, consensus_biomarkers, correlation_results)

    # Stampa risultati principali
    print("\n" + "=" * 90)
    print("RISULTATI FINALI - CONFRONTO INTEGRATO SAE+RF:")
    print("=" * 90)

    # Statistiche overlap SAE
    overlap = correlation_results['overlap']
    total_unique = len(comparison_df)

    print(f"\nSTATISTICHE OVERLAP TRA METODI SAE:")
    print(f"  - Batteri unici identificati: {total_unique}")
    print(f"  - Consenso tutti e 3 metodi SAE: {overlap['sae_all_three']}")
    print(f"  - SAE Gini + Permutation: {overlap['sae_gini_permutation']}")
    print(f"  - SAE Gini + Fold Change: {overlap['sae_gini_foldchange']}")
    print(f"  - SAE Permutation + Fold Change: {overlap['sae_permutation_foldchange']}")

    # Correlazioni SAE
    if correlation_results['correlations']:
        print(f"\nCORRELAZIONI TRA METODI SAE:")
        for method_pair, corr_data in correlation_results['correlations'].items():
            clean_name = method_pair.replace('sae_', '').replace('_', ' vs ').title()
            print(f"  - {clean_name}: {corr_data['correlation']:.3f} "
                  f"(p={corr_data['p_value']:.3f})")

    # Biomarcatori SAE più affidabili
    print(f"\nTOP 10 BIOMARCATORI SAE PIÙ AFFIDABILI (CONSENSUS):")
    for i, (_, row) in enumerate(consensus_biomarkers.head(10).iterrows(), 1):
        methods_indicators = []
        if row['In_SAE_Gini_Top']: methods_indicators.append("G")
        if row['In_SAE_Permutation_Top']: methods_indicators.append("P")
        if row['In_SAE_FC_Significant']: methods_indicators.append("FC")

        methods_str = "+".join(methods_indicators)

        print(f"{i:2d}. {row['Batterio']:<25} | "
              f"Score: {row['SAE_Consensus_Score']:.3f} | "
              f"Metodi SAE: [{methods_str}] | "
              f"Cat: {row['SAE_Consensus_Category'].replace('SAE_', '')}")

    # Evidenze più forti SAE
    strong_evidence = consensus_biomarkers[
        consensus_biomarkers['SAE_Livello_Evidenza'] == 'SAE_EVIDENZA_FORTE'
    ]

    if len(strong_evidence) > 0:
        print(f"\nBIOMARCATORI SAE CON EVIDENZA FORTE:")
        for _, row in strong_evidence.iterrows():
            print(f"  • {row['Batterio']} ({row['SAE_Consensus_Category'].replace('SAE_', '')})")
    else:
        print(f"\nNessun biomarcatore SAE con evidenza forte identificato.")
        print("Considera criteri meno stringenti o investigazione dei risultati.")

    # Raccomandazioni finali SAE
    print(f"\n RACCOMANDAZIONI FINALI SAE+RF:")

    if overlap['sae_all_three'] > 0:
        print(f"1.  ALTA FIDUCIA SAE: {overlap['sae_all_three']} batteri identificati da tutti e 3 metodi SAE")
        print("   → Candidati ottimali per validazione sperimentale (pipeline SAE+RF)")

    if len(consensus_biomarkers) > overlap['sae_all_three']:
        partial_consensus = len(consensus_biomarkers) - overlap['sae_all_three']
        print(f"2.   MEDIA FIDUCIA SAE: {partial_consensus} batteri con consenso parziale SAE")
        print("   → Richiedono validazione aggiuntiva")

    if correlation_results['correlations']:
        avg_correlation = np.mean([v['correlation'] for v in correlation_results['correlations'].values() if not np.isnan(v['correlation'])])
        if avg_correlation > 0.5:
            print(f"3.  COERENZA METODI SAE: Correlazione media {avg_correlation:.2f}")
            print("   → I metodi SAE sono largamente concordanti")
        else:
            print(f"3.   COERENZA LIMITATA SAE: Correlazione media {avg_correlation:.2f}")
            print("   → Investigare cause delle discrepanze tra metodi SAE")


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
        print(" Avvio confronto integrato explainability SAE+RF...")

        # Esegui confronto completo SAE
        results = run_sae_integrated_explainability_comparison()

        if results is not None:
            print(f"\nConfronto integrato SAE+RF completato con successo!")
            print(f" File generati:")
            for file_type, file_path in results['file_paths'].items():
                print(f"   - {file_type}: {file_path}")

    except Exception as e:
        print(f"ERRORE durante il confronto integrato SAE: {e}")
        logger.error(f"Errore completo: {e}")

