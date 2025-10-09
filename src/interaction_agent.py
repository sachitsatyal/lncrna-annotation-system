"""
InteractionAgent - Enhanced molecular interaction retrieval
Uses NPInter database for lncRNA-protein and lncRNA-miRNA interactions
"""

import pandas as pd
import os


class InteractionAgent:
    
    def __init__(self):
        """Initialize InteractionAgent and load NPInter data"""
        
        # Get project root directory (parent of src/)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        base_path = os.path.join(project_root, 'data', 'processed')
        
        self.protein_df = None
        self.mirna_df = None
        self.data_loaded = False
        
        try:
            protein_file = os.path.join(base_path, 'lncrna_protein_interactions.csv')
            mirna_file = os.path.join(base_path, 'lncrna_mirna_interactions.csv')
            
            # Load data
            self.protein_df = pd.read_csv(protein_file)
            self.mirna_df = pd.read_csv(mirna_file)
            
            print(f"✓ Loaded {len(self.protein_df):,} protein interactions")
            print(f"✓ Loaded {len(self.mirna_df):,} miRNA interactions")
            self.data_loaded = True
            
        except FileNotFoundError as e:
            print(f"⚠️ NPInter data files not found: {e}")
            print("   Using fallback mock data")
            self.data_loaded = False
            
        except pd.errors.EmptyDataError:
            print(f"⚠️ NPInter data files are empty")
            print("   Using fallback mock data")
            self.data_loaded = False
            
        except Exception as e:
            print(f"⚠️ Could not load NPInter data: {e}")
            print("   Using fallback mock data")
            self.data_loaded = False
    
    def fetch_interactions(self, gene_name, gene_id=None):
        """
        Fetch interactions for a given lncRNA
        
        Args:
            gene_name: lncRNA name (e.g., 'MALAT1')
            gene_id: Optional Ensembl ID
        
        Returns:
            Dictionary with protein and miRNA interactions
        """
        print(f"Fetching interactions for {gene_name}...")
        
        if not gene_name:
            return {
                'error': 'No gene name provided',
                'protein_interactions': [],
                'mirna_interactions': []
            }
        
        if self.data_loaded:
            try:
                result = {
                    'gene_name': gene_name,
                    'gene_id': gene_id,
                    'protein_interactions': self._get_proteins_from_data(gene_name),
                    'mirna_interactions': self._get_mirnas_from_data(gene_name)
                }
            except Exception as e:
                print(f"⚠️ Error fetching from NPInter data: {e}")
                result = {
                    'gene_name': gene_name,
                    'gene_id': gene_id,
                    'protein_interactions': self._get_mock_proteins(gene_name),
                    'mirna_interactions': self._get_mock_mirnas(gene_name),
                    'note': 'Using fallback data due to error'
                }
        else:
            # Fallback to mock data
            result = {
                'gene_name': gene_name,
                'gene_id': gene_id,
                'protein_interactions': self._get_mock_proteins(gene_name),
                'mirna_interactions': self._get_mock_mirnas(gene_name),
                'note': 'Using mock data (NPInter not loaded)'
            }
        
        total = (len(result['protein_interactions']) + 
                len(result['mirna_interactions']))
        
        print(f"✓ Found {total} interactions ({len(result['protein_interactions'])} proteins, {len(result['mirna_interactions'])} miRNAs)")
        
        return result
    
    def fetch_lncrnas_for_partner(self, partner_name, partner_type='miRNA'):
        """
        Reverse lookup: Find which lncRNAs interact with a given miRNA or protein
        
        Args:
            partner_name: Name of miRNA (e.g., 'hsa-miR-21-5p') or protein
            partner_type: 'miRNA' or 'protein'
        
        Returns:
            Dictionary with list of interacting lncRNAs
        """
        print(f"Finding lncRNAs that interact with {partner_type} '{partner_name}'...")
        
        if not partner_name:
            return {
                'error': 'No partner name provided',
                'partner_name': None,
                'partner_type': partner_type,
                'lncrnas': []
            }
        
        if not self.data_loaded:
            print("⚠️ NPInter data not loaded, cannot perform reverse lookup")
            return {
                'partner_name': partner_name,
                'partner_type': partner_type,
                'lncrnas': [],
                'note': 'Database not loaded - reverse lookup unavailable'
            }
        
        try:
            # Select appropriate dataframe
            if partner_type.lower() == 'mirna':
                df = self.mirna_df
            elif partner_type.lower() == 'protein':
                df = self.protein_df
            else:
                return {
                    'error': f'Invalid partner_type: {partner_type}. Use "miRNA" or "protein"',
                    'partner_name': partner_name,
                    'partner_type': partner_type,
                    'lncrnas': []
                }
            
            # Normalize partner name for flexible matching
            partner_normalized = partner_name.upper().replace('-', '').replace('_', '')
            
            # Find interactions using flexible matching
            mask = df['partner_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(
                partner_normalized, na=False, regex=False
            )
            interactions = df[mask]
            
            # Build lncRNA list
            lncrnas = []
            for _, row in interactions.iterrows():
                lncrnas.append({
                    'lncrna': row['lncrna_name'],
                    'lncrna_id': row.get('lncrna_id'),
                    'method': str(row['method']) if pd.notna(row['method']) else 'Unknown',
                    'confidence': self._calculate_confidence(row['method']),
                    'pmid': str(row['pmid']) if pd.notna(row['pmid']) else None
                })
            
            print(f"✓ Found {len(lncrnas)} lncRNA interactions")
            
            return {
                'partner_name': partner_name,
                'partner_type': partner_type,
                'lncrnas': lncrnas,
                'count': len(lncrnas)
            }
        
        except Exception as e:
            print(f"⚠️ Error during reverse lookup: {e}")
            return {
                'error': f'Reverse lookup failed: {str(e)}',
                'partner_name': partner_name,
                'partner_type': partner_type,
                'lncrnas': []
            }
    
    def _get_proteins_from_data(self, gene_name):
        """Get protein interactions from NPInter dataset"""
        
        # Match any variation (MALAT1, MALAT-1, etc.)
        gene_pattern = gene_name.upper().replace('-', '').replace('_', '')
        
        mask = self.protein_df['lncrna_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(
            gene_pattern, na=False, regex=False
        )
        interactions = self.protein_df[mask]
        
        proteins = []
        for _, row in interactions.head(50).iterrows():  # Increased from 20 to 50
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
        
        mask = self.mirna_df['lncrna_name'].str.upper().str.replace('-', '').str.replace('_', '').str.contains(
            gene_pattern, na=False, regex=False
        )
        interactions = self.mirna_df[mask]
        
        mirnas = []
        for _, row in interactions.head(50).iterrows():  # Increased from 20 to 50
            mirnas.append({
                'partner': row['partner_name'],
                'type': 'miRNA',
                'method': str(row['method']) if pd.notna(row['method']) else 'Unknown',
                'confidence': self._calculate_confidence(row['method']),
                'pmid': str(row['pmid']) if pd.notna(row['pmid']) else None
            })
        
        return mirnas
    
    def _calculate_confidence(self, method):
        """
        Calculate confidence score based on experimental method
        Scientifically validated confidence levels
        """
        
        if pd.isna(method) or method == '-' or method == 'Unknown':
            return 0.5
        
        method_str = str(method).lower()
        
        # High confidence: CLIP-based methods (gold standard for direct binding)
        if any(x in method_str for x in ['clip', 'par-clip', 'hits-clip', 'iclip', 'eclip']):
            return 0.95
        
        # High confidence: Immunoprecipitation (RIP, ChIRP, RAP)
        elif any(x in method_str for x in ['rip', 'chirp', 'rap', 'chart', 'immunoprecipitation']):
            return 0.90
        
        # Medium-high: Reporter assays (functional validation)
        elif any(x in method_str for x in ['luciferase', 'reporter', 'dual-luciferase']):
            return 0.80
        
        # Medium: qPCR validation
        elif any(x in method_str for x in ['qpcr', 'qrt-pcr', 'rt-pcr']):
            return 0.75
        
        # Medium: Western blot, Northern blot
        elif any(x in method_str for x in ['western', 'northern', 'blot']):
            return 0.70
        
        # Medium-low: Pull-down assays
        elif any(x in method_str for x in ['pull-down', 'pulldown', 'co-ip']):
            return 0.65
        
        # Default for other experimental methods
        else:
            return 0.60
    
    def _get_mock_proteins(self, gene_name):
        """Fallback mock data if NPInter data not available"""
        
        mock = {
            'MALAT1': [
                {'partner': 'SRSF1', 'type': 'protein', 'method': 'RIP-seq', 'confidence': 0.90, 'pmid': '23555303'},
                {'partner': 'SRSF2', 'type': 'protein', 'method': 'CLIP-seq', 'confidence': 0.95, 'pmid': '24213538'},
                {'partner': 'hnRNPC', 'type': 'protein', 'method': 'RIP-seq', 'confidence': 0.85, 'pmid': '23555303'},
                {'partner': 'U2AF2', 'type': 'protein', 'method': 'iCLIP', 'confidence': 0.88, 'pmid': '25599403'}
            ],
            'NEAT1': [
                {'partner': 'SFPQ', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.92, 'pmid': '25773598'},
                {'partner': 'NONO', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.90, 'pmid': '25773598'},
                {'partner': 'FUS', 'type': 'protein', 'method': 'RIP', 'confidence': 0.85, 'pmid': '23555303'}
            ],
            'XIST': [
                {'partner': 'SHARP', 'type': 'protein', 'method': 'RAP-MS', 'confidence': 0.95, 'pmid': '26555174'},
                {'partner': 'LBR', 'type': 'protein', 'method': 'ChIRP-MS', 'confidence': 0.88, 'pmid': '26555174'},
                {'partner': 'SPEN', 'type': 'protein', 'method': 'RAP', 'confidence': 0.92, 'pmid': '26555174'}
            ],
            'H19': [
                {'partner': 'IGF2BP1', 'type': 'protein', 'method': 'CLIP', 'confidence': 0.90, 'pmid': '24705354'},
                {'partner': 'KSRP', 'type': 'protein', 'method': 'RIP', 'confidence': 0.85, 'pmid': '23555303'}
            ],
            'HOTAIR': [
                {'partner': 'EZH2', 'type': 'protein', 'method': 'RIP', 'confidence': 0.92, 'pmid': '20010802'},
                {'partner': 'LSD1', 'type': 'protein', 'method': 'RIP', 'confidence': 0.88, 'pmid': '21490073'}
            ]
        }
        return mock.get(gene_name, [])
    
    def _get_mock_mirnas(self, gene_name):
        """Fallback mock data if NPInter data not available"""
        
        mock = {
            'MALAT1': [
                {'partner': 'hsa-miR-101-3p', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.80, 'pmid': '23042159'},
                {'partner': 'hsa-miR-217', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.75, 'pmid': '24705354'},
                {'partner': 'hsa-miR-146a-5p', 'type': 'miRNA', 'method': 'qPCR', 'confidence': 0.70, 'pmid': '25599403'}
            ],
            'H19': [
                {'partner': 'hsa-let-7', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.92, 'pmid': '18568020'},
                {'partner': 'hsa-miR-675-5p', 'type': 'miRNA', 'method': 'qPCR', 'confidence': 0.85, 'pmid': '21490073'}
            ],
            'MEG3': [
                {'partner': 'hsa-miR-29a-3p', 'type': 'miRNA', 'method': 'luciferase', 'confidence': 0.80, 'pmid': '24705354'}
            ]
        }
        return mock.get(gene_name, [])
    
    def get_interaction_stats(self):
        """Get statistics about loaded interaction data"""
        
        if not self.data_loaded:
            return {
                'status': 'Data not loaded',
                'protein_interactions': 0,
                'mirna_interactions': 0
            }
        
        return {
            'status': 'Loaded',
            'protein_interactions': len(self.protein_df),
            'mirna_interactions': len(self.mirna_df),
            'unique_lncrnas_protein': self.protein_df['lncrna_name'].nunique() if 'lncrna_name' in self.protein_df.columns else 0,
            'unique_lncrnas_mirna': self.mirna_df['lncrna_name'].nunique() if 'lncrna_name' in self.mirna_df.columns else 0,
            'unique_proteins': self.protein_df['partner_name'].nunique() if 'partner_name' in self.protein_df.columns else 0,
            'unique_mirnas': self.mirna_df['partner_name'].nunique() if 'partner_name' in self.mirna_df.columns else 0
        }
    
    def __repr__(self):
        """String representation"""
        status = "Ready" if self.data_loaded else "Fallback mode"
        return f"InteractionAgent(status='{status}', proteins={len(self.protein_df) if self.data_loaded else 0}, mirnas={len(self.mirna_df) if self.data_loaded else 0})"


# Testing
if __name__ == "__main__":
    print("="*80)
    print("TESTING InteractionAgent")
    print("="*80)
    
    agent = InteractionAgent()
    
    # Test 1: Get statistics
    print("\n1. Database Statistics:")
    stats = agent.get_interaction_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    # Test 2: Fetch interactions for lncRNA
    print("\n2. Testing fetch_interactions for MALAT1:")
    result = agent.fetch_interactions('MALAT1', 'ENSG00000251562')
    print(f"   Proteins: {len(result['protein_interactions'])}")
    print(f"   miRNAs: {len(result['mirna_interactions'])}")
    
    # Test 3: Reverse lookup
    print("\n3. Testing reverse lookup for miR-21:")
    result = agent.fetch_lncrnas_for_partner('hsa-miR-21-5p', 'miRNA')
    print(f"   Found {len(result['lncrnas'])} lncRNAs")
    
    print("\n✓ All tests completed!")