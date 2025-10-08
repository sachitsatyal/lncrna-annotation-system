import sys
sys.path.append('./src')

import networkx as nx
import matplotlib.pyplot as plt
import json
from datetime import datetime

from literature_agent import LiteratureAgent
from expression_agent import ExpressionAgent
from sequence_structure_agent import SequenceStructureAgent
from interaction_agent import InteractionAgent

from groq import Groq

class CompleteLncRNASystem:
    """
    End-to-end system: Query → Data Collection → Graph Building → NLG Answer
    """
    
    def __init__(self, groq_api_key):
        print("Initializing Complete lncRNA Annotation System...")
        
        self.lit_agent = LiteratureAgent()
        self.expr_agent = ExpressionAgent()
        self.seq_agent = SequenceStructureAgent()
        self.int_agent = InteractionAgent()
        
        self.groq_client = Groq(api_key=groq_api_key)
        
        self.current_graph = None
        self.current_results = None
        
        print("✓ System initialized")
    
    def process_query(self, query):
        """
        Complete pipeline: Query → Answer with reasoning
        """
        print("\n" + "="*80)
        print("🔬 COMPLETE lncRNA FUNCTIONAL ANNOTATION PIPELINE")
        print("="*80)
        print(f"\n📝 User Query: {query}\n")
        
        print("STEP 1: Query Understanding")
        print("-" * 40)
        analysis = self._orchestrate(query)
        
        print("\nSTEP 2: Data Collection")
        print("-" * 40)
        results = self._collect_data(analysis)
        
        print("\nSTEP 3: Knowledge Graph Construction")
        print("-" * 40)
        graph = self._build_graph(results)
        
        print("\nSTEP 4: Confidence Analysis")
        print("-" * 40)
        confidence_summary = self._calculate_confidence(graph)
        
        print("\nSTEP 5: Generating Natural Language Answer")
        print("-" * 40)
        answer = self._generate_answer(query, results, confidence_summary)
        
        self.current_graph = graph
        self.current_results = results
        
        return {
            'query': query,
            'answer': answer,
            'graph': graph,
            'results': results,
            'confidence': confidence_summary
        }
    
    def _orchestrate(self, query):
        """Use LLM to understand query and plan execution"""
        
        known_lncrnas = {
            'MALAT1': 'ENSG00000251562',
            'NEAT1': 'ENSG00000245532',
            'XIST': 'ENSG00000229807',
            'H19': 'ENSG00000130600',
            'HOTAIR': 'ENSG00000228630',
            'MEG3': 'ENSG00000214548'
        }
        
        prompt = f"""Analyze this lncRNA query and extract information.

Query: "{query}"

Known lncRNAs: {', '.join(known_lncrnas.keys())}

Available agents:
- literature: Research papers
- expression: Genomic location and expression
- sequence: Sequence and structure
- interaction: Protein and miRNA interactions

Respond EXACTLY in this format:
lncRNA: [name]
Intent: [what user wants]
Agents: [comma-separated]"""

        response = self.groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200
        )
        
        llm_output = response.choices[0].message.content.strip()
        
        lines = llm_output.strip().split('\n')
        lncrna_name = None
        lncrna_id = None
        intent = ""
        agents_needed = []
        
        for line in lines:
            if line.startswith('lncRNA:'):
                name = line.split(':', 1)[1].strip()
                if name in known_lncrnas:
                    lncrna_name = name
                    lncrna_id = known_lncrnas[name]
            elif line.startswith('Intent:'):
                intent = line.split(':', 1)[1].strip()
            elif line.startswith('Agents:'):
                agents_str = line.split(':', 1)[1].strip()
                agents_needed = [a.strip() for a in agents_str.split(',')]
        
        print(f"🤖 LLM Analysis:")
        print(f"   lncRNA: {lncrna_name}")
        print(f"   Intent: {intent}")
        print(f"   Agents: {', '.join(agents_needed)}")
        
        return {
            'lncrna_name': lncrna_name,
            'lncrna_id': lncrna_id,
            'intent': intent,
            'agents_needed': agents_needed
        }
    
    def _collect_data(self, analysis):
        """Call appropriate agents based on analysis"""
        
        results = {
            'lncrna_name': analysis['lncrna_name'],
            'lncrna_id': analysis['lncrna_id'],
            'intent': analysis['intent']
        }
        
        for agent in analysis['agents_needed']:
            if agent == 'literature':
                print("   → LiteratureAgent")
                results['literature'] = {
                    'papers': self.lit_agent.fetch_papers(analysis['lncrna_name'], max_results=5)
                }
            elif agent == 'expression':
                print("   → ExpressionAgent")
                results['expression'] = self.expr_agent.fetch_expression(
                    analysis['lncrna_id'], analysis['lncrna_name']
                )
            elif agent == 'sequence':
                print("   → SequenceStructureAgent")
                results['sequence'] = self.seq_agent.fetch_data(analysis['lncrna_id'])
            elif agent == 'interaction':
                print("   → InteractionAgent")
                results['interactions'] = self.int_agent.fetch_interactions(
                    analysis['lncrna_name'], analysis['lncrna_id']
                )
        
        print(f"   ✓ Data collected from {len(analysis['agents_needed'])} agents")
        return results
    
    def _build_graph(self, results):
        """Build knowledge graph from collected data"""
        
        graph = nx.MultiDiGraph()
        
        lncrna_node = f"lncrna:{results['lncrna_name']}"
        graph.add_node(lncrna_node, 
                      type='lncRNA',
                      name=results['lncrna_name'],
                      gene_id=results['lncrna_id'])
        
        if 'expression' in results:
            expr = results['expression']
            graph.nodes[lncrna_node]['chromosome'] = expr.get('chromosome')
            graph.nodes[lncrna_node]['location'] = f"{expr.get('start')}-{expr.get('end')}"
        
        if 'sequence' in results:
            seq = results['sequence']
            graph.nodes[lncrna_node]['length'] = seq.get('length')
            graph.nodes[lncrna_node]['gc_content'] = seq.get('gc_content')
        
        if 'interactions' in results:
            for protein in results['interactions'].get('protein_interactions', []):
                protein_node = f"protein:{protein['partner']}"
                graph.add_node(protein_node, type='protein', name=protein['partner'])
                graph.add_edge(lncrna_node, protein_node,
                             type='interacts_with',
                             interaction_type='RNA-protein',
                             method=protein['method'],
                             confidence=protein['confidence'])
            
            for mirna in results['interactions'].get('mirna_interactions', []):
                mirna_node = f"mirna:{mirna['partner']}"
                graph.add_node(mirna_node, type='miRNA', name=mirna['partner'])
                graph.add_edge(lncrna_node, mirna_node,
                             type='interacts_with',
                             interaction_type='RNA-miRNA',
                             method=mirna['method'],
                             confidence=mirna['confidence'])
        
        print(f"   ✓ Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        return graph
    
    def _calculate_confidence(self, graph):
        """Calculate confidence scores"""
        
        confidences = []
        for u, v, data in graph.edges(data=True):
            conf = data.get('confidence', 0.5)
            confidences.append(conf)
        
        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            high_conf = len([c for c in confidences if c >= 0.85])
        else:
            avg_conf = 0.0
            high_conf = 0
        
        summary = {
            'overall_confidence': round(avg_conf, 3),
            'high_confidence_count': high_conf,
            'total_edges': len(confidences)
        }
        
        print(f"   Overall confidence: {summary['overall_confidence']} ({self._confidence_level(avg_conf)})")
        print(f"   High-confidence interactions: {high_conf}/{len(confidences)}")
        
        return summary
    
    def _confidence_level(self, conf):
        if conf >= 0.9: return "Very High"
        elif conf >= 0.8: return "High"
        elif conf >= 0.6: return "Medium"
        else: return "Low"
    
    def _generate_answer(self, query, results, confidence_summary):
        """Generate natural language answer"""
        
        context_parts = []
        context_parts.append(f"lncRNA: {results['lncrna_name']}")
        
        if 'expression' in results:
            expr = results['expression']
            context_parts.append(f"Location: chr{expr.get('chromosome')}, {expr.get('start')}-{expr.get('end')}")
        
        if 'sequence' in results:
            seq = results['sequence']
            context_parts.append(f"Length: {seq.get('length')} nt, GC: {seq.get('gc_content')}%")
        
        if 'interactions' in results:
            proteins = results['interactions'].get('protein_interactions', [])
            mirnas = results['interactions'].get('mirna_interactions', [])
            
            if proteins:
                context_parts.append(f"\nProteins ({len(proteins)}):")
                for p in proteins:
                    context_parts.append(f"  - {p['partner']} (confidence: {p['confidence']})")
            
            if mirnas:
                context_parts.append(f"\nmiRNAs ({len(mirnas)}):")
                for m in mirnas:
                    context_parts.append(f"  - {m['partner']} (confidence: {m['confidence']})")
        
        context = "\n".join(context_parts)
        
        prompt = f"""You are an expert in lncRNA biology. Answer the question based on the data.

Question: "{query}"

Data:
{context}

Overall confidence: {confidence_summary['overall_confidence']}

Provide a clear, scientific answer. Start with yes/no if applicable, then explain with specific evidence and confidence levels.

Answer:"""

        response = self.groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        
        answer = response.choices[0].message.content.strip()
        
        print("\n" + "="*80)
        print("💬 FINAL ANSWER")
        print("="*80)
        print(answer)
        print("="*80)
        
        return answer
    
    def visualize_graph(self):
        """Visualize the knowledge graph"""
        
        if self.current_graph is None:
            print("No graph to visualize. Run a query first.")
            return
        
        plt.figure(figsize=(12, 8))
        
        pos = nx.spring_layout(self.current_graph, k=2, iterations=50)
        
        node_colors = []
        node_sizes = []
        for node, data in self.current_graph.nodes(data=True):
            node_type = data.get('type')
            if node_type == 'lncRNA':
                node_colors.append('#FF6B6B')
                node_sizes.append(3000)
            elif node_type == 'protein':
                node_colors.append('#4ECDC4')
                node_sizes.append(2000)
            elif node_type == 'miRNA':
                node_colors.append('#95E1D3')
                node_sizes.append(2000)
        
        nx.draw_networkx_nodes(self.current_graph, pos,
                              node_color=node_colors,
                              node_size=node_sizes,
                              alpha=0.9)
        
        for u, v, data in self.current_graph.edges(data=True):
            confidence = data.get('confidence', 0.5)
            if confidence >= 0.9:
                color, width = '#2ECC71', 3
            elif confidence >= 0.8:
                color, width = '#F39C12', 2
            else:
                color, width = '#95A5A6', 1
            
            nx.draw_networkx_edges(self.current_graph, pos, [(u, v)],
                                  edge_color=color, width=width,
                                  alpha=0.6, arrows=True, arrowsize=20)
        
        labels = {node: data.get('name', node) 
                 for node, data in self.current_graph.nodes(data=True)}
        nx.draw_networkx_labels(self.current_graph, pos, labels, 
                               font_size=10, font_weight='bold')
        
        plt.title("Knowledge Graph", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
