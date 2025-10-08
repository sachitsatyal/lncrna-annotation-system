import requests

class LiteratureAgent:
    
    def __init__(self):
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    def fetch_papers(self, lncrna_name, max_results=20):
        print(f"Searching PubMed for {lncrna_name}...")
        
        search_url = f"{self.base_url}/esearch.fcgi"
        search_params = {
            'db': 'pubmed',
            'term': lncrna_name,
            'retmax': max_results,
            'retmode': 'json'
        }
        
        response = requests.get(search_url, params=search_params)
        search_data = response.json()
        paper_ids = search_data['esearchresult']['idlist']
        print(f"Found {len(paper_ids)} papers")
        
        if not paper_ids:
            return []
        
        fetch_url = f"{self.base_url}/esummary.fcgi"
        fetch_params = {
            'db': 'pubmed',
            'id': ','.join(paper_ids),
            'retmode': 'json'
        }
        
        response = requests.get(fetch_url, params=fetch_params)
        details = response.json()
        
        papers = []
        for paper_id in paper_ids:
            if paper_id in details['result']:
                paper_info = details['result'][paper_id]
                papers.append({
                    'pmid': paper_id,
                    'title': paper_info.get('title', 'No title'),
                    'authors': paper_info.get('authors', []),
                    'journal': paper_info.get('source', 'Unknown'),
                    'year': paper_info.get('pubdate', 'Unknown').split()[0],
                })
        
        return papers
