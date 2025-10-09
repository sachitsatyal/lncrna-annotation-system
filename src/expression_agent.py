"""
ExpressionAgent - Enhanced genomic location and expression data retrieval
Uses Ensembl REST API with comprehensive error handling
"""

import requests


class ExpressionAgent:
    
    def __init__(self):
        """Initialize ExpressionAgent with Ensembl API"""
        self.base_url = "https://rest.ensembl.org"
        self.timeout = 30
        print("ExpressionAgent initialized with Ensembl REST API")
    
    def fetch_expression(self, gene_id, gene_name):
        """
        Fetch genomic location and expression data from Ensembl
        
        Args:
            gene_id: Ensembl gene ID (e.g., ENSG00000251562)
            gene_name: Gene symbol (e.g., MALAT1)
        
        Returns:
            Dictionary with genomic location and metadata
        """
        print(f"Fetching expression data for {gene_name}...")
        
        # Validate input
        if not gene_id:
            print("⚠️ No gene ID provided")
            return {
                'error': 'No gene ID provided',
                'gene_name': gene_name
            }
        
        # Build URL
        url = f"{self.base_url}/lookup/id/{gene_id}"
        headers = {"Content-Type": "application/json"}
        
        try:
            # Make API request
            response = requests.get(url, headers=headers, timeout=self.timeout)
            
            # Handle different response codes
            if response.status_code == 200:
                data = response.json()
                
                # Extract comprehensive information
                result = {
                    'gene_id': gene_id,
                    'gene_name': gene_name,
                    'chromosome': data.get('seq_region_name', 'Unknown'),
                    'start': data.get('start', 0),
                    'end': data.get('end', 0),
                    'strand': self._format_strand(data.get('strand', 0)),
                    'biotype': data.get('biotype', 'lncRNA'),
                    'description': data.get('description', 'No description available'),
                    'assembly': data.get('assembly_name', 'GRCh38'),
                    'source': 'Ensembl'
                }
                
                # Calculate genomic span
                if result['start'] and result['end']:
                    result['genomic_span'] = result['end'] - result['start'] + 1
                
                # Format chromosome nicely
                if result['chromosome'] and result['chromosome'] != 'Unknown':
                    result['location_string'] = f"chr{result['chromosome']}:{result['start']:,}-{result['end']:,}"
                else:
                    result['location_string'] = 'Location unknown'
                
                print(f"✓ Found gene info: {result['location_string']}")
                return result
            
            elif response.status_code == 400:
                print(f"⚠️ Bad request for {gene_id}")
                return {
                    'error': 'Invalid gene ID format',
                    'gene_id': gene_id,
                    'gene_name': gene_name
                }
            
            elif response.status_code == 404:
                print(f"⚠️ Gene {gene_id} not found in Ensembl")
                return {
                    'error': f'Gene not found in Ensembl database',
                    'gene_id': gene_id,
                    'gene_name': gene_name,
                    'note': 'This gene may not be in the current Ensembl release or ID may be outdated'
                }
            
            elif response.status_code == 429:
                print(f"⚠️ Rate limit exceeded")
                return {
                    'error': 'Ensembl API rate limit exceeded',
                    'gene_id': gene_id,
                    'gene_name': gene_name,
                    'note': 'Please wait a moment and try again'
                }
            
            else:
                print(f"⚠️ Ensembl API error: {response.status_code}")
                return {
                    'error': f'Ensembl API returned status code {response.status_code}',
                    'gene_id': gene_id,
                    'gene_name': gene_name
                }
        
        except requests.exceptions.Timeout:
            print(f"⚠️ Request timeout after {self.timeout} seconds")
            return {
                'error': 'Ensembl API request timed out',
                'gene_id': gene_id,
                'gene_name': gene_name,
                'note': 'Ensembl server may be slow or unavailable'
            }
        
        except requests.exceptions.ConnectionError:
            print(f"⚠️ Connection error")
            return {
                'error': 'Could not connect to Ensembl API',
                'gene_id': gene_id,
                'gene_name': gene_name,
                'note': 'Check your internet connection'
            }
        
        except requests.exceptions.RequestException as e:
            print(f"⚠️ Request error: {e}")
            return {
                'error': f'Request failed: {str(e)}',
                'gene_id': gene_id,
                'gene_name': gene_name
            }
        
        except ValueError as e:
            print(f"⚠️ JSON parsing error: {e}")
            return {
                'error': 'Invalid response from Ensembl API',
                'gene_id': gene_id,
                'gene_name': gene_name,
                'note': 'Response could not be parsed as JSON'
            }
        
        except Exception as e:
            print(f"⚠️ Unexpected error: {e}")
            return {
                'error': f'Unexpected error: {str(e)}',
                'gene_id': gene_id,
                'gene_name': gene_name
            }
    
    def _format_strand(self, strand_value):
        """
        Format strand information to human-readable format
        
        Args:
            strand_value: 1, -1, or 0
        
        Returns:
            Formatted strand string
        """
        if strand_value == 1:
            return '+ (forward)'
        elif strand_value == -1:
            return '- (reverse)'
        else:
            return 'Unknown'
    
    def fetch_transcript_info(self, gene_id):
        """
        Fetch detailed transcript information for a gene
        
        Args:
            gene_id: Ensembl gene ID
        
        Returns:
            Dictionary with transcript details
        """
        print(f"Fetching transcript information for {gene_id}...")
        
        if not gene_id:
            return {'error': 'No gene ID provided'}
        
        url = f"{self.base_url}/lookup/id/{gene_id}?expand=1"
        headers = {"Content-Type": "application/json"}
        
        try:
            response = requests.get(url, headers=headers, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                transcripts = data.get('Transcript', [])
                
                transcript_list = []
                for transcript in transcripts:
                    transcript_list.append({
                        'transcript_id': transcript.get('id'),
                        'length': transcript.get('length', 0),
                        'biotype': transcript.get('biotype'),
                        'is_canonical': transcript.get('is_canonical', 0) == 1
                    })
                
                print(f"✓ Found {len(transcript_list)} transcripts")
                
                return {
                    'gene_id': gene_id,
                    'num_transcripts': len(transcript_list),
                    'transcripts': transcript_list
                }
            
            else:
                return {'error': f'API error: {response.status_code}'}
        
        except Exception as e:
            print(f"⚠️ Error fetching transcripts: {e}")
            return {'error': str(e)}
    
    def check_api_status(self):
        """
        Check if Ensembl API is accessible
        
        Returns:
            Boolean indicating API status
        """
        try:
            url = f"{self.base_url}/info/ping"
            headers = {"Content-Type": "application/json"}
            
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if data.get('ping', 0) == 1:
                    print("✓ Ensembl API is accessible")
                    return True
            
            print("⚠️ Ensembl API is not responding correctly")
            return False
            
        except Exception as e:
            print(f"⚠️ Cannot reach Ensembl API: {e}")
            return False
    
    def __repr__(self):
        """String representation"""
        return f"ExpressionAgent(api='{self.base_url}', timeout={self.timeout}s)"


# Testing
if __name__ == "__main__":
    print("="*80)
    print("TESTING ExpressionAgent")
    print("="*80)
    
    agent = ExpressionAgent()
    
    # Check API status
    print("\n1. Checking Ensembl API status...")
    agent.check_api_status()
    
    # Test with valid gene
    print("\n2. Testing with MALAT1...")
    result = agent.fetch_expression('ENSG00000251562', 'MALAT1')
    
    if 'error' not in result:
        print(f"   Gene: {result['gene_name']}")
        print(f"   Location: {result['location_string']}")
        print(f"   Strand: {result['strand']}")
        print(f"   Genomic span: {result.get('genomic_span', 0):,} bp")
    else:
        print(f"   Error: {result['error']}")
    
    # Test with invalid gene
    print("\n3. Testing with invalid gene ID...")
    result = agent.fetch_expression('INVALID123', 'TestGene')
    print(f"   Error handled: {'error' in result}")
    
    print("\n✓ All tests completed!")