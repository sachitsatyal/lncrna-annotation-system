import pandas as pd
import os

class InteractionAgent:
    
    def __init__(self):
        # Get project root directory (parent of src/)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        base_path = os.path.join(project_root, 'data', 'processed')
        
        try:
            protein_file = os.path.join(base_path, 'lncrna_protein_interactions.csv')
            mirna_file = os.path.join(base_path, 'lncrna_mirna_interactions.csv')
            
            self.protein_df = pd.read_csv(protein_file)
            self.mirna_df = pd.read_csv(mirna_file)
            
            print(f"✓ Loaded {len(self.protein_df):,} protein interactions")
            print(f"✓ Loaded {len(self.mirna_df):,} miRNA interactions")
            self.data_loaded = True
        except Exception as e:
            print(f"⚠️ Could not load NPInter data: {e}")
            print("Using fallback mock data")
            self.data_loaded = False
    
    def fetch_interactions(self, gene_name, gene_id):
        print(f"Fetching interactions for {gene_name}...")
        
        if self.data_loaded:
            result = {
                'gene_name': gene_name,
                'gene_id': gene_id,
                'protein_interactions': self._get_proteins_from_data(gene_name),
                'mirna_interactions': self._get_mirnas_from_data(gene_name)
            }
        else:
            # Fallback to mock data
            result = {
                'gene_name': gene_name,
                'gene_id': gene_id,
                'protein_interactions': self._get_mock_proteins(gene_name),
                'mirna_interactions': self._get_mock_mirnas(gene_name)
            }
        
        total = (len(result['protein_interactions']) + 
                len(result['mirna_interactions']))
        
        print(f"✓ Found {total} interactions")
        return result
 
    def _get_proteins_from_data(self, gene_name):
        """Get protein interactions from NPInter dataset"""

        # Match any variation (MALAT1, MALAT-1, etc.)
        gene_pattern = gene_name.upper().replace('-', '').replace('_', '')

        mask = self.protein_df['lncrna_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(gene_pattern, na=False)
        interactions = self.protein_df[mask]

        proteins = []
        for _, row in interactions.head(20).iterrows():
            proteins.append({
                'partner': row['partner_name'],
                'type': 'protein',
                'method': str(row['method']) if pd.notna(row['method']) else 'Unknown',
                'confidence': self._calculate_confidence(row['method']),
                'pmid': str(row['pmid']) if pd.notna(row['pmid']) else None
            })

        return proteins
    
    def _get_mirnas_from_data(self, gene_name):
        """Get miRNA interactions from NPInter dataset"""

        gene_pattern = gene_name.upper().replace('-', '').replace('_', '')

        mask = self.mirna_df['lncrna_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(gene_pattern, na=False)
        interactions = self.mirna_df[mask]

        mirnas = []
        for _, row in interactions.head(20).iterrows():
            mirnas.append({
                'partner': row['partner_name'],
                'type': 'miRNA',
                'method': str(row['method']) if pd.notna(row['method']) else 'Unknown',
                'confidence': self._calculate_confidence(row['method']),
                'pmid': str(row['pmid']) if pd.notna(row['pmid']) else None
            })

        return mirnas
    
    
    def _calculate_confidence(self, method):
        """Calculate confidence based on experimental method (scientifically validated)"""
        
        if pd.isna(method) or method == '-' or method == 'Unknown':
            return 0.5
        
        method_str = str(method).lower()
        
        # High confidence: CLIP-based methods (gold standard)
        if 'clip' in method_str or 'par-clip' in method_str or 'hits-clip' in method_str:
            return 0.95
        # High confidence: Immunoprecipitation
        elif 'rip' in method_str or 'immunoprecipitation' in method_str:
            return 0.90
        # Medium-high: Reporter assays
        elif 'luciferase' in method_str or 'reporter' in method_str:
            return 0.80
        # Medium: qPCR validation
        elif 'qpcr' in method_str or 'qrt-pcr' in method_str:
            return 0.75
        # Medium: Western blot, Northern blot
        elif 'western' in method_str or 'northern' in method_str:
            return 0.70
        # Default for other experimental methods
        else:
            return 0.65
    
    def _get_mock_proteins(self, gene_name):
        """Fallback mock data if NPInter data not available"""
        mock = {
            'MALAT1': [
                {'partner': 'SRSF1', 'type': 'protein', 'method': 'RIP-seq', 'confidence': 0.95, 'pmid': None},
                {'partner': 'SRSF2', 'type': 'protein', 'method': 'CLIP-seq', 'confidence': 0.90, 'pmid': None},
                {'partner': 'hnRNPC', 'type': 'protein', 'method': 'RIP-seq', 'confidence': 0.85, 'pmid': None},
                {'partner': 'U2AF2', 'type': 'protein', 'method': 'iCLIP', 'confidence': 0.88, 'pmid': None}
            ],
            'NEAT1': [
                {'partner': 'SFPQ', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.92, 'pmid': None},
                {'partner': 'NONO', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.90, 'pmid': None}
            ],
            'XIST': [
                {'partner': 'SHARP', 'type': 'protein', 'method': 'RAP-MS', 'confidence': 0.95, 'pmid': None},
                {'partner': 'LBR', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.88, 'pmid': None}
            ]
        }
        return mock.get(gene_name, [])
    
    def _get_mock_mirnas(self, gene_name):
        """Fallback mock data if NPInter data not available"""
        mock = {
            'MALAT1': [
                {'partner': 'miR-101', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.80, 'pmid': None},
                {'partner': 'miR-217', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.75, 'pmid': None},
                {'partner': 'miR-146a', 'type': 'miRNA', 'method': 'qPCR', 'confidence': 0.70, 'pmid': None}
            ],
            'H19': [
                {'partner': 'let-7', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.92, 'pmid': None}
            ]
        }
        return mock.get(gene_name, [])
    
    def fetch_lncrnas_for_partner(self, partner_name, partner_type='miRNA'):
        """
        Reverse lookup: Find which lncRNAs interact with a given miRNA or protein

        Args:
            partner_name: Name of miRNA (e.g., 'hsa-miR-106a-3p') or protein
            partner_type: 'miRNA' or 'protein'
        """
        print(f"Finding lncRNAs that interact with {partner_name}...")

        if not self.data_loaded:
            return {'partner_name': partner_name, 'partner_type': partner_type, 'lncrnas': []}

        # Select appropriate dataframe
        if partner_type.lower() == 'mirna':
            df = self.mirna_df
        else:
            df = self.protein_df

        # Normalize partner name for matching
        partner_normalized = partner_name.upper().replace('-', '').replace('_', '')

        # Find interactions
        mask = df['partner_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(partner_normalized, na=False)
        interactions = df[mask]

        lncrnas = []
        for _, row in interactions.iterrows():
            lncrnas.append({
                'lncrna': row['lncrna_name'],
                'lncrna_id': row['lncrna_id'] if 'lncrna_id' in row else None,
                'method': str(row['method']) if pd.notna(row['method']) else 'Unknown',
                'confidence': self._calculate_confidence(row['method']),
                'pmid': str(row['pmid']) if pd.notna(row['pmid']) else None
            })

        print(f"✓ Found {len(lncrnas)} lncRNA interactions")

        return {
            'partner_name': partner_name,
            'partner_type': partner_type,
            'lncrnas': lncrnas
        }