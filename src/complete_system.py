"""
CompleteLncRNASystem - Enhanced Multi-Agent System
with Intent Detection and Specialized Response Formatting
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import networkx as nx
import matplotlib.pyplot as plt
import json
from datetime import datetime

# Import agents with error handling
try:
    from literature_agent import LiteratureAgent
    from expression_agent import ExpressionAgent
    from sequence_structure_agent import SequenceStructureAgent
    from interaction_agent import InteractionAgent
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Current directory: {current_dir}")
    print(f"Files in directory: {os.listdir(current_dir)}")
    raise

from groq import Groq


class CompleteLncRNASystem:
    
    def __init__(self, groq_api_key):
        print("Initializing Complete lncRNA Annotation System...")
        
        # Initialize all agents
        self.lit_agent = LiteratureAgent()
        self.expr_agent = ExpressionAgent()
        self.seq_agent = SequenceStructureAgent()
        self.int_agent = InteractionAgent()
        
        # LLM client
        self.groq_client = Groq(api_key=groq_api_key)
        
        # Current state
        self.current_graph = None
        self.current_results = None
        
        print("✓ System initialized with enhanced capabilities")
        print("  → Intent detection enabled")
        print("  → Structure prediction ready")
        print("  → Response formatting active")
    
    def process_query(self, query):
        """
        Complete pipeline with intent-aware response generation
        """
        print("\n" + "="*80)
        print("🔬 COMPLETE lncRNA FUNCTIONAL ANNOTATION PIPELINE")
        print("="*80)
        print(f"\n📝 User Query: {query}\n")
        
        print("STEP 1: Query Understanding & Intent Detection")
        print("-" * 40)
        analysis = self._orchestrate(query)
        
        print("\nSTEP 2: Data Collection")
        print("-" * 40)
        results = self._collect_data(analysis)
        
        print("\nSTEP 3: Knowledge Graph Construction")
        print("-" * 40)
        graph = self._build_graph(results, analysis)
        
        print("\nSTEP 4: Confidence Analysis")
        print("-" * 40)
        confidence_summary = self._calculate_confidence(graph)
        
        print("\nSTEP 5: Intent-Aware Answer Generation")
        print("-" * 40)
        answer = self._generate_answer(query, results, confidence_summary, analysis)
        
        self.current_graph = graph
        self.current_results = results
        
        return {
            'query': query,
            'answer': answer,
            'graph': graph,
            'results': results,
            'confidence': confidence_summary,
            'intent': analysis.get('specific_intent')
        }
    
    def _orchestrate(self, query):
        """
        Enhanced query analysis with intent detection
        Uses SequenceStructureAgent database for lncRNA validation
        """
        
        # Enhanced prompt WITHOUT hardcoded list
        prompt = f"""Analyze this RNA biology query and extract detailed information.

Query: "{query}"

Note: We have access to ALL human lncRNAs (20,282 genes) and miRNAs (2,656) in our databases.

Query types:
- lncRNA query: asking about a specific lncRNA
- miRNA query: asking about a microRNA  
- Reverse query: asking which lncRNAs interact with a miRNA/protein

Specific intents (what user wants to know):
- structure: RNA secondary structure, folding, hairpin, stem-loop
- mfe: Minimum free energy, stability, thermodynamics
- sequence: Nucleotide sequence, bases
- location: Genomic coordinates, chromosome position
- interaction: Binding partners, targets, interactions
- expression: Where/when expressed
- general: Overview or multiple aspects

Available agents:
- expression: Genomic location and expression data
- sequence: Sequence retrieval and comprehensive analysis
- structure: RNA secondary structure prediction (ViennaRNA)
- interaction: Protein and miRNA interactions

Respond EXACTLY in this format:
QueryType: [lncRNA, miRNA, or reverse]
Entity: [name of RNA/protein - extract exact name from query]
EntityType: [lncRNA, miRNA, or protein]
SpecificIntent: [structure, mfe, sequence, location, interaction, expression, or general]
Agents: [comma-separated list]

Example:
Query: "What is the structure of DANCR?"
QueryType: lncRNA
Entity: DANCR
EntityType: lncRNA
SpecificIntent: structure
Agents: sequence, structure"""

        response = self.groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=250
        )
        
        llm_output = response.choices[0].message.content.strip()
        
        # Parse LLM output
        lines = llm_output.strip().split('\n')
        query_type = 'lncRNA'
        entity_name = None
        entity_type = 'lncRNA'
        entity_id = None
        specific_intent = 'general'
        agents_needed = []
        
        for line in lines:
            if line.startswith('QueryType:'):
                query_type = line.split(':', 1)[1].strip().lower()
            elif line.startswith('Entity:'):
                entity_name = line.split(':', 1)[1].strip()
            elif line.startswith('EntityType:'):
                entity_type = line.split(':', 1)[1].strip().lower()
            elif line.startswith('SpecificIntent:'):
                specific_intent = line.split(':', 1)[1].strip().lower()
            elif line.startswith('Agents:'):
                agents_str = line.split(':', 1)[1].strip()
                agents_needed = [a.strip() for a in agents_str.split(',')]
        
        # Validate and get lncRNA ID from SequenceStructureAgent database
        if entity_type == 'lncrna' and entity_name:
            entity_id = self._get_ensembl_id_from_name(entity_name)
            if not entity_id:
                print(f"   ⚠️ lncRNA '{entity_name}' not found in database")
                # Try fuzzy search
                suggestions = self.seq_agent.search_by_partial_name(entity_name, 'lncRNA', limit=5)
                if suggestions:
                    print(f"   💡 Did you mean: {', '.join([s['gene_name'] for s in suggestions[:3]])}?")
        
        # Auto-add structure agent if intent is structure/mfe
        if specific_intent in ['structure', 'mfe'] and 'structure' not in agents_needed:
            agents_needed.append('structure')
        
        # Auto-add sequence agent if structure is needed
        if 'structure' in agents_needed and 'sequence' not in agents_needed:
            agents_needed.append('sequence')
        
        print(f"🤖 LLM Analysis:")
        print(f"   Query Type: {query_type}")
        print(f"   Entity: {entity_name} ({entity_type})")
        print(f"   Ensembl ID: {entity_id if entity_id else 'Not found'}")
        print(f"   Specific Intent: {specific_intent}")
        print(f"   Agents: {', '.join(agents_needed)}")
        
        return {
            'query_type': query_type,
            'entity_name': entity_name,
            'entity_type': entity_type,
            'entity_id': entity_id,
            'specific_intent': specific_intent,
            'agents_needed': agents_needed
        }
    
    def _get_ensembl_id_from_name(self, gene_name):
        """
        Get Ensembl ID from gene name using SequenceStructureAgent database
        """
        try:
            # Normalize name
            gene_norm = gene_name.upper().replace('-', '').replace('_', '')
            
            # Search in lncRNA index
            if gene_norm in self.seq_agent.lncrna_index:
                transcripts = self.seq_agent.lncrna_index[gene_norm]
                if transcripts:
                    return transcripts[0]['ensembl_id']
            
            return None
            
        except Exception as e:
            print(f"   ⚠️ Error looking up gene: {e}")
            return None
    
    def _collect_data(self, analysis):
        """
        Enhanced data collection with structure prediction support
        """
        
        results = {
            'query_type': analysis['query_type'],
            'entity_name': analysis['entity_name'],
            'entity_type': analysis['entity_type'],
            'entity_id': analysis['entity_id'],
            'specific_intent': analysis['specific_intent']
        }
        
        # Handle reverse queries (miRNA/protein → lncRNAs)
        if analysis['query_type'] == 'reverse':
            print(f"   → InteractionAgent (Reverse Lookup)")
            results['reverse_interactions'] = self.int_agent.fetch_lncrnas_for_partner(
                analysis['entity_name'], 
                analysis['entity_type']
            )
            return results
        
        # Determine if structure prediction is needed
        need_structure = analysis['specific_intent'] in ['structure', 'mfe']
        
        # Handle normal lncRNA/miRNA queries
        for agent in analysis['agents_needed']:
            
            if agent == 'expression' and analysis['entity_id']:
                print("   → ExpressionAgent")
                try:
                    results['expression'] = self.expr_agent.fetch_expression(
                        analysis['entity_id'], 
                        analysis['entity_name']
                    )
                except Exception as e:
                    print(f"   ⚠️ Expression fetch failed: {e}")
                    results['expression'] = {'error': str(e)}
            
            elif agent == 'sequence':
                print("   → SequenceStructureAgent (Sequence Analysis)")
                try:
                    # Fetch comprehensive sequence data
                    results['sequence'] = self.seq_agent.fetch_data(
                        gene_id=analysis['entity_id'],
                        gene_name=analysis['entity_name'],
                        entity_type=analysis['entity_type'],
                        include_structure=False  # Structure done separately
                    )
                except Exception as e:
                    print(f"   ⚠️ Sequence fetch failed: {e}")
                    results['sequence'] = {'error': str(e)}
            
            elif agent == 'structure':
                print("   → StructurePredictor (RNA Folding)")
                try:
                    # Get sequence first if not already fetched
                    if 'sequence' not in results:
                        seq_data = self.seq_agent.fetch_data(
                            gene_id=analysis['entity_id'],
                            gene_name=analysis['entity_name'],
                            entity_type=analysis['entity_type'],
                            include_structure=False
                        )
                        results['sequence'] = seq_data

                    # Get the actual sequence
                    sequence = results['sequence'].get('sequence')

                    if sequence:
                        # Import structure predictor HERE (not at top)
                        try:
                            from structure_predictor import predict_rna_structure

                            # For lncRNAs, predict structure of first 500 nt
                            # For miRNAs, use full sequence (they're short)
                            if analysis['entity_type'] == 'mirna':
                                # Use precursor if available, otherwise mature
                                if 'precursor' in results['sequence'] and results['sequence']['precursor']:
                                    pred_seq = results['sequence']['precursor'].get('sequence', sequence)
                                else:
                                    pred_seq = sequence
                            else:
                                # lncRNA - use first 500 nt
                                pred_seq = sequence[:500]

                            print(f"      Predicting structure for {len(pred_seq)} nt...")

                            # Predict structure
                            structure_result = predict_rna_structure(pred_seq, method='mfe')

                            results['structure'] = structure_result
                            results['structure_region'] = 'complete' if len(pred_seq) == len(sequence) else f'5\' {len(pred_seq)}nt region'

                            print(f"      ✓ MFE: {structure_result.get('mfe', 'N/A')} kcal/mol")

                        except ImportError:
                            print("   ⚠️ structure_predictor module not found")
                            results['structure'] = {'error': 'Structure predictor not available'}
                    else:
                        results['structure'] = {'error': 'No sequence available for structure prediction'}

                except ImportError:
                    print(f"   ⚠️ Structure predictor not available")
                    results['structure'] = {'error': 'ViennaRNA not installed'}
                except Exception as e:
                    print(f"   ⚠️ Structure prediction failed: {e}")
                    results['structure'] = {'error': str(e)}
            
            elif agent == 'interaction':
                print("   → InteractionAgent")
                try:
                    results['interactions'] = self.int_agent.fetch_interactions(
                        analysis['entity_name'], 
                        analysis['entity_id']
                    )
                except Exception as e:
                    print(f"   ⚠️ Interaction fetch failed: {e}")
                    results['interactions'] = {'error': str(e)}
        
        print(f"   ✓ Data collection complete")
        return results
    
    def _format_context_by_intent(self, query, results, analysis):
        """
        Format context based on specific user intent
        Prioritizes relevant information
        """
        
        intent = analysis.get('specific_intent', 'general')
        
        if intent == 'structure':
            return self._format_structure_context(results)
        elif intent == 'mfe':
            return self._format_mfe_context(results)
        elif intent == 'sequence':
            return self._format_sequence_context(results)
        elif intent == 'location':
            return self._format_location_context(results)
        elif intent == 'interaction':
            return self._format_interaction_context(results)
        elif intent == 'expression':
            return self._format_expression_context(results)
        else:
            return self._format_general_context(results)
    
    def _format_structure_context(self, results):
        """Format context focusing on RNA secondary structure"""
        
        context = f"🎯 RNA SECONDARY STRUCTURE ANALYSIS\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'structure' in results and 'error' not in results['structure']:
            struct = results['structure']
            
            context += f"\nStructure (Dot-Bracket Notation):\n"
            context += f"{struct.get('dot_bracket', 'N/A')}\n"
            
            context += f"\nStructural Elements:\n"
            analysis = struct.get('analysis', {})
            context += f"  • Base pairs: {analysis.get('base_pairs', 'N/A')}\n"
            context += f"  • Hairpin loops: {analysis.get('hairpin_loops', 'N/A')}\n"
            context += f"  • Stems (helices): {len(analysis.get('stems', []))}\n"
            context += f"  • Complexity: {analysis.get('structural_complexity', 'N/A')}\n"
            
            context += f"\nEnergy (for context):\n"
            context += f"  • MFE: {struct.get('mfe', 'N/A')} kcal/mol\n"
            context += f"  • Stability: {analysis.get('stability', 'N/A')}\n"
            
            if 'structure_region' in results:
                context += f"\nNote: Structure predicted for {results['structure_region']}\n"
        else:
            context += "\n⚠️ Structure prediction not available\n"
        
        # Add sequence context
        if 'sequence' in results:
            seq = results['sequence']
            context += f"\nSequence Context:\n"
            context += f"  • Length: {seq.get('length', 'N/A')} nt\n"
            context += f"  • GC content: {seq.get('gc_content', 'N/A')}%\n"
        
        return context
    
    def _format_mfe_context(self, results):
        """Format context focusing on thermodynamic energy"""
        
        context = f"🎯 THERMODYNAMIC ENERGY ANALYSIS\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'structure' in results and 'error' not in results['structure']:
            struct = results['structure']
            
            context += f"\nMinimum Free Energy (MFE):\n"
            context += f"  • MFE: {struct.get('mfe', 'N/A')} kcal/mol\n"
            context += f"  • MFE per nucleotide: {struct.get('mfe_per_nt', 'N/A')} kcal/mol/nt\n"
            
            analysis = struct.get('analysis', {})
            context += f"  • Stability: {analysis.get('stability', 'N/A')}\n"
            
            context += f"\nInterpretation:\n"
            stability = analysis.get('stability', '')
            if 'Very stable' in stability:
                context += "  • This RNA has very strong secondary structure formation\n"
                context += "  • Negative MFE indicates thermodynamically favorable folding\n"
            elif 'Stable' in stability:
                context += "  • This RNA has favorable secondary structure\n"
            else:
                context += "  • This RNA has relatively weak secondary structure\n"
            
            context += f"\nStructural Features (supporting data):\n"
            context += f"  • Base pairs: {analysis.get('base_pairs', 'N/A')}\n"
            context += f"  • Structure: {struct.get('dot_bracket', 'N/A')[:60]}...\n"
            
            if 'structure_region' in results:
                context += f"\nNote: Analysis for {results['structure_region']}\n"
        else:
            context += "\n⚠️ Energy analysis not available\n"
        
        # Sequence context
        if 'sequence' in results:
            seq = results['sequence']
            context += f"\nSequence Properties:\n"
            context += f"  • Length: {seq.get('length', 'N/A')} nt\n"
            context += f"  • GC content: {seq.get('gc_content', 'N/A')}% (affects stability)\n"
        
        return context
    
    def _format_sequence_context(self, results):
        """Format context focusing on nucleotide sequence"""
        
        context = f"🎯 NUCLEOTIDE SEQUENCE\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'sequence' in results and 'error' not in results['sequence']:
            seq = results['sequence']
            
            full_seq = seq.get('sequence', '')
            
            if full_seq:
                context += f"\nFull Sequence ({len(full_seq)} nucleotides):\n"
                context += f"First 200 nt: {full_seq[:200]}...\n"
                if len(full_seq) > 200:
                    context += f"Last 100 nt: ...{full_seq[-100:]}\n"
                
                context += f"\nSequence Properties:\n"
                context += f"  • Length: {len(full_seq):,} nt\n"
                context += f"  • GC content: {seq.get('gc_content', 'N/A')}%\n"
                
                if 'composition' in seq:
                    comp = seq['composition']
                    context += f"  • A: {comp.get('counts', {}).get('A', 0)}, "
                    context += f"T: {comp.get('counts', {}).get('T', 0)}, "
                    context += f"G: {comp.get('counts', {}).get('G', 0)}, "
                    context += f"C: {comp.get('counts', {}).get('C', 0)}\n"
                
                if 'coding_potential' in seq:
                    context += f"  • Coding potential: {seq.get('coding_potential', 'N/A')}\n"
                
                # miRNA-specific info
                if results.get('entity_type') == 'mirna':
                    if 'seed_sequence' in seq:
                        context += f"  • Seed sequence (nt 2-8): {seq.get('seed_sequence', 'N/A')}\n"
        else:
            context += "\n⚠️ Sequence not available\n"
        
        return context
    
    def _format_location_context(self, results):
        """Format context focusing on genomic location"""
        
        context = f"🎯 GENOMIC LOCATION\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'expression' in results and 'error' not in results['expression']:
            expr = results['expression']
            
            context += f"\nChromosomal Position:\n"
            context += f"  • Chromosome: {expr.get('chromosome', 'N/A')}\n"
            context += f"  • Start: {expr.get('start', 'N/A'):,}\n"
            context += f"  • End: {expr.get('end', 'N/A'):,}\n"
            context += f"  • Strand: {expr.get('strand', 'N/A')}\n"
            
            if expr.get('start') and expr.get('end'):
                span = expr['end'] - expr['start']
                context += f"  • Genomic span: {span:,} bp\n"
        else:
            context += "\n⚠️ Location data not available\n"
        
        # Add sequence length for context
        if 'sequence' in results:
            seq = results['sequence']
            context += f"\nTranscript Information:\n"
            context += f"  • Transcript length: {seq.get('length', 'N/A'):,} nt\n"
            
            if 'num_isoforms' in seq:
                context += f"  • Number of isoforms: {seq.get('num_isoforms', 'N/A')}\n"
        
        return context
    
    def _format_interaction_context(self, results):
        """Format context focusing on molecular interactions"""
        
        context = f"🎯 MOLECULAR INTERACTIONS\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'interactions' in results and 'error' not in results['interactions']:
            interactions = results['interactions']
            
            proteins = interactions.get('protein_interactions', [])
            mirnas = interactions.get('mirna_interactions', [])
            
            if proteins:
                context += f"\nProtein Interactions ({len(proteins)}):\n"
                for p in proteins[:15]:  # Top 15
                    context += f"  • {p['partner']} - {p['method']} (confidence: {p['confidence']})\n"
            
            if mirnas:
                context += f"\nmiRNA Interactions ({len(mirnas)}):\n"
                for m in mirnas[:15]:  # Top 15
                    context += f"  • {m['partner']} - {m['method']} (confidence: {m['confidence']})\n"
            
            if not proteins and not mirnas:
                context += "\n⚠️ No interactions found in database\n"
        else:
            context += "\n⚠️ Interaction data not available\n"
        
        return context
    
    def _format_expression_context(self, results):
        """Format context focusing on expression patterns"""
        
        context = f"🎯 EXPRESSION INFORMATION\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        if 'expression' in results and 'error' not in results['expression']:
            expr = results['expression']
            
            context += f"\nGenomic Context:\n"
            context += f"  • Location: chr{expr.get('chromosome', 'N/A')}:{expr.get('start', 'N/A')}-{expr.get('end', 'N/A')}\n"
            context += f"  • Biotype: {expr.get('biotype', 'lncRNA')}\n"
        else:
            context += "\n⚠️ Expression data not available\n"
        
        context += "\nNote: Detailed tissue-specific expression data requires additional databases\n"
        
        return context
    
    def _format_general_context(self, results):
        """Format comprehensive context for general queries"""
        
        context = f"📊 COMPREHENSIVE ANALYSIS\n\n"
        context += f"Gene: {results.get('entity_name', 'Unknown')}\n"
        
        # Location
        if 'expression' in results and 'error' not in results['expression']:
            expr = results['expression']
            context += f"\nLocation: chr{expr.get('chromosome', 'N/A')}:{expr.get('start', 'N/A')}-{expr.get('end', 'N/A')}\n"
        
        # Sequence
        if 'sequence' in results and 'error' not in results['sequence']:
            seq = results['sequence']
            context += f"Length: {seq.get('length', 'N/A'):,} nt, GC: {seq.get('gc_content', 'N/A')}%\n"
            
            if seq.get('sequence'):
                context += f"Sequence preview: {seq['sequence'][:100]}...\n"
        
        # Structure
        if 'structure' in results and 'error' not in results['structure']:
            struct = results['structure']
            context += f"\nStructure: MFE = {struct.get('mfe', 'N/A')} kcal/mol\n"
        
        # Interactions
        if 'interactions' in results and 'error' not in results['interactions']:
            interactions = results['interactions']
            proteins = interactions.get('protein_interactions', [])
            mirnas = interactions.get('mirna_interactions', [])
            
            context += f"\nInteractions:\n"
            context += f"  • Proteins: {len(proteins)}\n"
            context += f"  • miRNAs: {len(mirnas)}\n"
        
        return context
    
    def _generate_answer(self, query, results, confidence_summary, analysis):
        """
        Generate intent-aware natural language answer
        Uses specialized prompts based on user's specific intent
        """
        
        intent = analysis.get('specific_intent', 'general')
        
        # Format context based on intent
        focused_context = self._format_context_by_intent(query, results, analysis)
        
        # Create intent-specific prompt
        if intent == 'structure':
            prompt = self._create_structure_prompt(query, focused_context, confidence_summary)
        elif intent == 'mfe':
            prompt = self._create_mfe_prompt(query, focused_context, confidence_summary)
        elif intent == 'sequence':
            prompt = self._create_sequence_prompt(query, focused_context, confidence_summary)
        elif intent == 'location':
            prompt = self._create_location_prompt(query, focused_context, confidence_summary)
        elif intent == 'interaction':
            prompt = self._create_interaction_prompt(query, focused_context, confidence_summary)
        elif intent == 'expression':
            prompt = self._create_expression_prompt(query, focused_context, confidence_summary)
        else:
            prompt = self._create_general_prompt(query, focused_context, confidence_summary)
        
        # Generate answer with LLM
        try:
            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=800
            )
            
            answer = response.choices[0].message.content.strip()
            
        except Exception as e:
            answer = f"Error generating answer: {str(e)}\n\nRaw data available in results."
        
        print("\n" + "="*80)
        print("💬 FINAL ANSWER")
        print("="*80)
        print(answer)
        print("="*80)
        
        return answer
    
    def _create_structure_prompt(self, query, context, confidence):
        """Prompt focused on RNA secondary structure"""
        
        return f"""You are an RNA structural biologist. Answer focusing on RNA secondary structure.

Question: "{query}"

PRIMARY FOCUS - RNA Structure:
{context}

Instructions:
1. Start with a direct answer about the RNA structure
2. Explain the secondary structure in clear terms (stems, loops, hairpins)
3. Describe what the dot-bracket notation shows
4. Mention the structural stability (MFE) as supporting evidence
5. Explain biological significance of the structure if relevant
6. Use clear language - explain technical terms

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on structure):"""
    
    def _create_mfe_prompt(self, query, context, confidence):
        """Prompt focused on thermodynamic energy"""
        
        return f"""You are an RNA biophysicist. Answer focusing on thermodynamic stability and energy.

Question: "{query}"

PRIMARY FOCUS - Thermodynamic Energy:
{context}

Instructions:
1. Start with the MFE value prominently
2. Explain what the MFE means for RNA stability
3. Interpret whether this indicates stable or unstable folding
4. Compare to typical values if relevant
5. Mention structural features only as supporting evidence
6. Explain in accessible terms - what does negative MFE mean?

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on energy and stability):"""
    
    def _create_sequence_prompt(self, query, context, confidence):
        """Prompt focused on nucleotide sequence"""
        
        return f"""You are a molecular biologist. Answer focusing on the nucleotide sequence.

Question: "{query}"

PRIMARY FOCUS - Nucleotide Sequence:
{context}

Instructions:
1. Provide the sequence prominently if requested
2. Describe sequence properties (length, GC content, composition)
3. Mention any notable sequence features
4. For miRNAs, highlight the seed sequence
5. Keep structure/location info minimal unless asked
6. Format the sequence clearly

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on sequence):"""
    
    def _create_location_prompt(self, query, context, confidence):
        """Prompt focused on genomic location"""
        
        return f"""You are a genomics expert. Answer focusing on chromosomal location.

Question: "{query}"

PRIMARY FOCUS - Genomic Location:
{context}

Instructions:
1. Start with the chromosome and coordinates prominently
2. Describe the genomic context clearly
3. Mention strand orientation
4. Note the genomic span if relevant
5. Keep other details (sequence, structure) minimal
6. Use standard genomic coordinate notation

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on genomic location):"""
    
    def _create_interaction_prompt(self, query, context, confidence):
        """Prompt focused on molecular interactions"""
        
        return f"""You are an expert in RNA-protein and RNA-RNA interactions. Answer focusing on binding partners.

Question: "{query}"

PRIMARY FOCUS - Molecular Interactions:
{context}

Instructions:
1. List the key interacting partners prominently
2. Mention the experimental methods used
3. Highlight high-confidence interactions
4. Explain biological significance of key interactions
5. Note the number of interactions found
6. Keep sequence/structure details minimal

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on interactions):"""
    
    def _create_expression_prompt(self, query, context, confidence):
        """Prompt focused on expression patterns"""
        
        return f"""You are an expert in gene expression. Answer focusing on where and when this RNA is expressed.

Question: "{query}"

PRIMARY FOCUS - Expression Information:
{context}

Instructions:
1. Provide available expression information prominently
2. Note any tissue or cell-type specificity if known
3. Mention genomic context as supporting information
4. Be honest about limitations in expression data
5. Suggest where more detailed expression data could be found

Overall data confidence: {confidence['overall_confidence']}

Answer (focus on expression):"""
    
    def _create_general_prompt(self, query, context, confidence):
        """Prompt for comprehensive overview"""
        
        return f"""You are an expert in lncRNA biology. Provide a comprehensive answer covering all relevant aspects.

Question: "{query}"

Comprehensive Data:
{context}

Instructions:
1. Provide a well-rounded answer covering multiple aspects
2. Organize information logically (location, sequence, structure, interactions)
3. Highlight the most important findings
4. Use clear headers or sections if presenting multiple aspects
5. Maintain scientific accuracy while being accessible
6. Note confidence levels for key claims

Overall data confidence: {confidence['overall_confidence']}

Answer (comprehensive):"""
    
    def _build_graph(self, results, analysis):
        """Build knowledge graph from collected data"""
        
        graph = nx.MultiDiGraph()
        
        # Handle reverse queries (miRNA/protein → lncRNAs)
        if results.get('query_type') == 'reverse':
            partner_node = f"{results['entity_type']}:{results['entity_name']}"
            graph.add_node(partner_node, 
                          type=results['entity_type'],
                          name=results['entity_name'])
            
            if 'reverse_interactions' in results:
                for lncrna in results['reverse_interactions'].get('lncrnas', []):
                    lncrna_node = f"lncrna:{lncrna['lncrna']}"
                    graph.add_node(lncrna_node, type='lncRNA', name=lncrna['lncrna'])
                    graph.add_edge(partner_node, lncrna_node,
                                 type='interacts_with',
                                 method=lncrna['method'],
                                 confidence=lncrna['confidence'])
            
            print(f"   ✓ Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
            return graph
        
        # Handle normal lncRNA/miRNA queries
        entity_node = f"{results['entity_type']}:{results['entity_name']}"
        graph.add_node(entity_node, 
                      type=results['entity_type'],
                      name=results['entity_name'],
                      gene_id=results['entity_id'])
        
        # Add genomic location
        if 'expression' in results and 'error' not in results['expression']:
            expr = results['expression']
            graph.nodes[entity_node]['chromosome'] = expr.get('chromosome')
            graph.nodes[entity_node]['location'] = f"{expr.get('start')}-{expr.get('end')}"
        
        # Add sequence properties
        if 'sequence' in results and 'error' not in results['sequence']:
            seq = results['sequence']
            graph.nodes[entity_node]['length'] = seq.get('length')
            graph.nodes[entity_node]['gc_content'] = seq.get('gc_content')
            
            # Add structure properties if available
            if 'structure' in results and 'error' not in results['structure']:
                struct = results['structure']
                graph.nodes[entity_node]['mfe'] = struct.get('mfe')
                graph.nodes[entity_node]['base_pairs'] = struct.get('analysis', {}).get('base_pairs')
        
        # Add interaction edges
        if 'interactions' in results and 'error' not in results['interactions']:
            interactions = results['interactions']
            
            for protein in interactions.get('protein_interactions', []):
                protein_node = f"protein:{protein['partner']}"
                graph.add_node(protein_node, type='protein', name=protein['partner'])
                graph.add_edge(entity_node, protein_node,
                             type='interacts_with',
                             interaction_type='RNA-protein',
                             method=protein['method'],
                             confidence=protein['confidence'])
            
            for mirna in interactions.get('mirna_interactions', []):
                mirna_node = f"mirna:{mirna['partner']}"
                graph.add_node(mirna_node, type='miRNA', name=mirna['partner'])
                graph.add_edge(entity_node, mirna_node,
                             type='interacts_with',
                             interaction_type='RNA-miRNA',
                             method=mirna['method'],
                             confidence=mirna['confidence'])
        
        print(f"   ✓ Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
        return graph
    
    def _calculate_confidence(self, graph):
        """Calculate confidence scores (keep existing)"""
        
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
        """Assess confidence level"""
        if conf >= 0.9: return "Very High"
        elif conf >= 0.8: return "High"
        elif conf >= 0.6: return "Medium"
        else: return "Low"
    
    def visualize_graph(self, filename=None, show_plot=True):
        """
        Enhanced knowledge graph visualization
        
        Args:
            filename: Save to file if provided
            show_plot: Display plot interactively
        """
        
        if self.current_graph is None:
            print("No graph to visualize. Run a query first.")
            return
        
        plt.figure(figsize=(14, 10))
        
        # Layout - spring layout with better spacing
        pos = nx.spring_layout(self.current_graph, k=2.5, iterations=50, seed=42)
        
        # Determine node colors and sizes based on type
        node_colors = []
        node_sizes = []
        node_shapes = []
        
        for node, data in self.current_graph.nodes(data=True):
            node_type = data.get('type', 'unknown')
            
            if node_type == 'lncRNA':
                node_colors.append('#FF6B6B')  # Red
                node_sizes.append(3500)
            elif node_type == 'protein':
                node_colors.append('#4ECDC4')  # Teal
                node_sizes.append(2200)
            elif node_type in ['miRNA', 'mirna']:
                node_colors.append('#95E1D3')  # Light green
                node_sizes.append(2200)
            else:
                node_colors.append('#95A5A6')  # Gray
                node_sizes.append(2000)
        
        # Draw nodes
        nx.draw_networkx_nodes(
            self.current_graph, pos,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.9,
            linewidths=2,
            edgecolors='white'
        )
        
        # Draw edges with confidence-based styling
        for u, v, data in self.current_graph.edges(data=True):
            confidence = data.get('confidence', 0.5)
            
            # Color and width based on confidence
            if confidence >= 0.9:
                color, width, style = '#2ECC71', 3.5, 'solid'  # Green
            elif confidence >= 0.8:
                color, width, style = '#F39C12', 2.5, 'solid'  # Orange
            elif confidence >= 0.6:
                color, width, style = '#3498DB', 2.0, 'solid'  # Blue
            else:
                color, width, style = '#95A5A6', 1.5, 'dashed'  # Gray, dashed
            
            nx.draw_networkx_edges(
                self.current_graph, pos, [(u, v)],
                edge_color=color,
                width=width,
                style=style,
                alpha=0.7,
                arrows=True,
                arrowsize=25,
                arrowstyle='->'
            )
        
        # Draw labels
        labels = {node: data.get('name', node.split(':')[1] if ':' in node else node) 
                 for node, data in self.current_graph.nodes(data=True)}
        
        nx.draw_networkx_labels(
            self.current_graph, pos, labels,
            font_size=11,
            font_weight='bold',
            font_color='#2C3E50'
        )
        
        # Add title with entity information
        if self.current_results:
            entity_name = self.current_results.get('entity_name', 'Unknown')
            title = f"Knowledge Graph: {entity_name}"
            
            # Add stats to title
            n_nodes = self.current_graph.number_of_nodes()
            n_edges = self.current_graph.number_of_edges()
            title += f"\n({n_nodes} nodes, {n_edges} interactions)"
        else:
            title = "Knowledge Graph"
        
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF6B6B', 
                      markersize=15, label='lncRNA', markeredgecolor='white', markeredgewidth=2),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4ECDC4', 
                      markersize=12, label='Protein', markeredgecolor='white', markeredgewidth=2),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#95E1D3', 
                      markersize=12, label='miRNA', markeredgecolor='white', markeredgewidth=2),
            plt.Line2D([0], [0], color='#2ECC71', linewidth=3, label='High confidence (≥0.9)'),
            plt.Line2D([0], [0], color='#F39C12', linewidth=2.5, label='Good confidence (≥0.8)'),
            plt.Line2D([0], [0], color='#95A5A6', linewidth=1.5, linestyle='--', label='Lower confidence')
        ]
        
        plt.legend(handles=legend_elements, loc='upper left', fontsize=10, 
                  framealpha=0.9, edgecolor='gray')
        
        plt.axis('off')
        plt.tight_layout()
        
        # Save if filename provided
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✓ Graph saved to {filename}")
        
        # Show if requested
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def export_results(self, filename='results.json'):
        """
        Export current results to JSON file
        
        Args:
            filename: Output filename
        """
        
        if self.current_results is None:
            print("No results to export. Run a query first.")
            return
        
        # Convert results to JSON-serializable format
        export_data = {
            'timestamp': datetime.now().isoformat(),
            'entity': self.current_results.get('entity_name'),
            'entity_type': self.current_results.get('entity_type'),
            'results': self._make_json_serializable(self.current_results)
        }
        
        # Add graph info
        if self.current_graph:
            export_data['graph'] = {
                'nodes': self.current_graph.number_of_nodes(),
                'edges': self.current_graph.number_of_edges(),
                'node_list': [{'id': n, **data} for n, data in self.current_graph.nodes(data=True)],
                'edge_list': [{'source': u, 'target': v, **data} 
                             for u, v, data in self.current_graph.edges(data=True)]
            }
        
        # Write to file
        try:
            with open(filename, 'w') as f:
                json.dump(export_data, f, indent=2)
            print(f"✓ Results exported to {filename}")
        except Exception as e:
            print(f"✗ Error exporting results: {e}")
    
    def _make_json_serializable(self, obj):
        """Convert complex objects to JSON-serializable format"""
        
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        else:
            return str(obj)
    
    def get_system_status(self):
        """
        Get current system status and capabilities
        """
        
        status = {
            'agents': {
                'SequenceStructureAgent': {
                    'status': 'Ready',
                    'gencode_genes': len(self.seq_agent.lncrna_index),
                    'gencode_sequences': len(self.seq_agent.lncrna_sequences),
                    'mirbase_mirnas': len(self.seq_agent.mirna_index)
                },
                'InteractionAgent': {
                    'status': 'Ready',
                    'data_loaded': self.int_agent.data_loaded
                },
                'ExpressionAgent': {
                    'status': 'Ready',
                    'ensembl_api': 'Available'
                },
                'LiteratureAgent': {
                    'status': 'Ready',
                    'pubmed_api': 'Available'
                }
            },
            'capabilities': {
                'sequence_analysis': True,
                'structure_prediction': True,
                'interaction_lookup': True,
                'expression_data': True,
                'literature_search': True,
                'intent_detection': True,
                'reverse_lookup': True
            },
            'current_session': {
                'has_graph': self.current_graph is not None,
                'has_results': self.current_results is not None
            }
        }
        
        return status
    
    def print_system_status(self):
        """Print formatted system status"""
        
        status = self.get_system_status()
        
        print("\n" + "="*80)
        print("SYSTEM STATUS")
        print("="*80)
        
        print("\nAgents:")
        for agent_name, agent_info in status['agents'].items():
            print(f"\n  {agent_name}:")
            for key, value in agent_info.items():
                print(f"    • {key}: {value}")
        
        print("\nCapabilities:")
        for capability, enabled in status['capabilities'].items():
            symbol = "✓" if enabled else "✗"
            print(f"  {symbol} {capability.replace('_', ' ').title()}")
        
        print("\nCurrent Session:")
        for key, value in status['current_session'].items():
            symbol = "✓" if value else "✗"
            print(f"  {symbol} {key.replace('_', ' ').title()}")
        
        print("\n" + "="*80)
    
    def __repr__(self):
        """String representation"""
        return f"""CompleteLncRNASystem(
    Agents: 4 active
    Database: {len(self.seq_agent.lncrna_index)} lncRNAs, {len(self.seq_agent.mirna_index)} miRNAs
    Status: {'Active session' if self.current_results else 'Ready'}
)"""


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("COMPLETE lncRNA SYSTEM - TEST MODE")
    print("="*80)
    
    # Initialize (requires a Groq API key in the GROQ_API_KEY environment variable)
    import os
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Set the GROQ_API_KEY environment variable to run this example.")
    system = CompleteLncRNASystem(groq_api_key=api_key)
    
    # Print status
    system.print_system_status()
    
    # Example queries
    test_queries = [
        "What is the structure of MALAT1?",
        "Show me the MFE of miR-21",
        "Give me the sequence of XIST",
        "Where is NEAT1 located?",
        "What proteins does H19 interact with?"
    ]
    
    print("\n" + "="*80)
    print("EXAMPLE QUERIES")
    print("="*80)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. {query}")
    
    print("\nTo run a query:")
    print("result = system.process_query('What is the structure of MALAT1?')")
    print("system.visualize_graph()")
    
    
    
    
    
    