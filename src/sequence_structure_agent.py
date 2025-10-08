import requests

class SequenceStructureAgent:
    
    def __init__(self):
        self.ensembl_url = "https://rest.ensembl.org"
    
    def fetch_data(self, gene_id):
        print(f"Fetching sequence and structure for {gene_id}...")
        
        # Get gene info
        gene_info = self._fetch_gene_info(gene_id)
        
        # Get actual sequence
        sequence = self._fetch_sequence(gene_id)
        
        if gene_info and sequence:
            result = {
                'gene_id': gene_id,
                'sequence': sequence,
                'length': len(sequence),
                'gc_content': self._calculate_gc_content(sequence),
                'has_polyA': self._check_polya(sequence),
                'repeat_content': self._estimate_repeats(sequence)
            }
            print(f"✓ Got sequence ({result['length']} nt)")
            return result
        
        return None
    
    def _fetch_gene_info(self, gene_id):
        url = f"{self.ensembl_url}/lookup/id/{gene_id}"
        headers = {"Content-Type": "application/json"}
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        
        return None
    
    def _fetch_sequence(self, gene_id):
        """Fetch the actual nucleotide sequence"""
        url = f"{self.ensembl_url}/sequence/id/{gene_id}"
        headers = {"Content-Type": "text/plain"}
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.text.strip()
        except Exception as e:
            print(f"Error fetching sequence: {e}")
        
        return None
    
    def _calculate_gc_content(self, sequence):
        if not sequence:
            return 0
        
        gc_count = sequence.upper().count('G') + sequence.upper().count('C')
        return round((gc_count / len(sequence)) * 100, 2)
    
    def _check_polya(self, sequence):
        if not sequence:
            return False
        
        tail = sequence[-100:].upper()
        a_count = tail.count('A')
        return a_count > 70
    
    def _estimate_repeats(self, sequence):
        if not sequence or len(sequence) < 100:
            return "Unknown"
        
        # Simple repeat detection
        sample = sequence[:1000].upper()
        unique_kmers = len(set([sample[i:i+6] for i in range(len(sample)-6)]))
        total_kmers = len(sample) - 6
        
        diversity = unique_kmers / total_kmers if total_kmers > 0 else 0
        
        if diversity < 0.3:
            return "High"
        elif diversity < 0.6:
            return "Medium"
        else:
            return "Low"