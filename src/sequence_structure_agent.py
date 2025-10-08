import requests

class SequenceStructureAgent:
    
    def __init__(self):
        self.base_url = "https://rest.ensembl.org"
    
    def fetch_data(self, gene_id):
        print(f"Fetching sequence and structure for {gene_id}...")
        
        url = f"{self.base_url}/sequence/id/{gene_id}"
        headers = {"Content-Type": "application/json"}
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            data = response.json()
            
            sequence = data.get('seq', '')
            
            result = {
                'gene_id': gene_id,
                'sequence': sequence,
                'length': len(sequence),
                'gc_content': self._calculate_gc(sequence),
                'has_polyA': self._check_polyA(sequence),
                'repeat_content': self._check_repeats(sequence)
            }
            
            print(f"✓ Got sequence ({len(sequence)} nt)")
            return result
            
        except Exception as e:
            print(f"Error: {e}")
            return {}
    
    def _calculate_gc(self, sequence):
        if not sequence:
            return 0.0
        gc_count = sequence.upper().count('G') + sequence.upper().count('C')
        return round((gc_count / len(sequence)) * 100, 2)
    
    def _check_polyA(self, sequence):
        return 'AAAAAAA' in sequence.upper()
    
    def _check_repeats(self, sequence):
        repeats = ['GGGG', 'CCCC', 'AAAA', 'TTTT']
        count = sum(sequence.upper().count(r) for r in repeats)
        return count
