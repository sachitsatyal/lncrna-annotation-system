import requests

class ExpressionAgent:
    
    def __init__(self):
        self.base_url = "https://rest.ensembl.org"
    
    def fetch_expression(self, gene_id, gene_name):
        print(f"Fetching expression for {gene_name}...")
        
        url = f"{self.base_url}/lookup/id/{gene_id}"
        headers = {"Content-Type": "application/json"}
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            data = response.json()
            
            result = {
                'gene_id': gene_id,
                'gene_name': gene_name,
                'chromosome': data.get('seq_region_name', 'Unknown'),
                'start': data.get('start', 0),
                'end': data.get('end', 0),
                'strand': data.get('strand', 0),
                'biotype': data.get('biotype', 'Unknown')
            }
            
            print(f"✓ Found gene info")
            return result
            
        except Exception as e:
            print(f"Error: {e}")
            return {}
