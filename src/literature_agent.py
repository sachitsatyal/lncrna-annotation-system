import requests
import time

class LiteratureAgent:
    
    def __init__(self):
        self.pubmed_base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    
    def fetch_papers(self, gene_name, max_results=5):
        print(f"Searching PubMed for {gene_name}...")
        
        try:
            # Search PubMed
            search_url = f"{self.pubmed_base}esearch.fcgi"
            search_params = {
                'db': 'pubmed',
                'term': f'{gene_name} AND lncRNA',
                'retmax': max_results,
                'retmode': 'json'
            }
            
            search_response = requests.get(search_url, params=search_params, timeout=10)
            search_data = search_response.json()
            
            # Check if results exist
            if 'esearchresult' not in search_data:
                print(f"⚠️ No search results structure found")
                return []
            
            if 'idlist' not in search_data['esearchresult']:
                print(f"⚠️ No papers found for {gene_name}")
                return []
            
            paper_ids = search_data['esearchresult']['idlist']
            
            if not paper_ids:
                print(f"⚠️ Empty result for {gene_name}")
                return []
            
            print(f"✓ Found {len(paper_ids)} papers")
            
            # Fetch paper details
            time.sleep(0.5)  # Rate limiting
            
            fetch_url = f"{self.pubmed_base}esummary.fcgi"
            fetch_params = {
                'db': 'pubmed',
                'id': ','.join(paper_ids),
                'retmode': 'json'
            }
            
            fetch_response = requests.get(fetch_url, params=fetch_params, timeout=10)
            fetch_data = fetch_response.json()
            
            papers = []
            if 'result' in fetch_data:
                for pmid in paper_ids:
                    if pmid in fetch_data['result']:
                        paper = fetch_data['result'][pmid]
                        papers.append({
                            'pmid': pmid,
                            'title': paper.get('title', 'No title'),
                            'authors': paper.get('authors', []),
                            'journal': paper.get('source', 'Unknown'),
                            'year': paper.get('pubdate', 'Unknown')
                        })
            
            return papers
            
        except requests.exceptions.Timeout:
            print(f"⚠️ PubMed request timed out")
            return []
        except requests.exceptions.RequestException as e:
            print(f"⚠️ PubMed request failed: {e}")
            return []
        except KeyError as e:
            print(f"⚠️ Unexpected PubMed response structure: {e}")
            return []
        except Exception as e:
            print(f"⚠️ Error fetching papers: {e}")
            return []