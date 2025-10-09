"""
SequenceStructureAgent - Comprehensive sequence and structure analysis
Uses GENCODE for lncRNAs, miRBase for miRNAs, with ViennaRNA structure prediction
"""

"""
SequenceStructureAgent - Comprehensive sequence and structure analysis
Uses GENCODE for lncRNAs, miRBase for miRNAs, with ViennaRNA structure prediction
"""

import requests
import re
import os
import json
from collections import defaultdict

# Import Bio with error handling
try:
    from Bio import SeqIO
    from Bio.SeqUtils import gc_fraction
except ImportError:
    print("Warning: Biopython not installed. Install with: pip install biopython")
    SeqIO = None
    gc_fraction = None

class SequenceStructureAgent:
    
    def __init__(self, coordinator=None):
        """
        Initialize agent with local databases and API fallback
        
        Args:
            coordinator: Optional AgentCoordinator for inter-agent communication
        """
        print("Initializing SequenceStructureAgent...")
        
        # Paths to data files
        self.gencode_fasta = "data/gencode/gencode.v46.lncRNA_transcripts.fa"
        self.mirbase_mature = "data/mirbase/mature.fa"
        self.mirbase_hairpin = "data/mirbase/hairpin.fa"
        
        # Ensembl API as fallback
        self.ensembl_url = "https://rest.ensembl.org"
        
        # Agent coordinator for inter-agent communication
        self.coordinator = coordinator
        
        # Load databases into memory
        self.lncrna_index = None
        self.lncrna_sequences = None
        self.mirna_index = None
        self.mirna_sequences = None
        
        self._load_databases()
        
        print(f"✓ SequenceStructureAgent initialized")
    
    def _load_databases(self):
        """Load GENCODE and miRBase databases into memory with indexing"""
        
        print("  Loading databases...")
        
        # Load lncRNAs from GENCODE
        if os.path.exists(self.gencode_fasta):
            self.lncrna_index, self.lncrna_sequences = self._load_gencode()
            print(f"  ✓ Loaded {len(self.lncrna_index)} lncRNA genes from GENCODE")
        else:
            print(f"  ⚠️ GENCODE file not found: {self.gencode_fasta}")
            self.lncrna_index = {}
            self.lncrna_sequences = {}
        
        # Load miRNAs from miRBase
        if os.path.exists(self.mirbase_mature):
            self.mirna_index, self.mirna_sequences = self._load_mirbase()
            print(f"  ✓ Loaded {len(self.mirna_index)} human miRNAs from miRBase")
        else:
            print(f"  ⚠️ miRBase file not found: {self.mirbase_mature}")
            self.mirna_index = {}
            self.mirna_sequences = {}
    
    def _load_gencode(self):
        """
        Load GENCODE lncRNA database
        Returns: (index_dict, sequences_dict)
        """
        index = defaultdict(list)
        sequences = {}
        
        try:
            for record in SeqIO.parse(self.gencode_fasta, "fasta"):
                # Parse header: ENST|ENSG|HAVANA_G|HAVANA_T|transcript_name|gene_name|length|
                parts = record.description.split('|')
                
                transcript_id = parts[0]
                ensembl_id = parts[1] if len(parts) > 1 else ""
                gene_name = parts[5] if len(parts) > 5 else "Unknown"
                
                # Normalize gene name for indexing
                gene_name_norm = gene_name.upper().replace('-', '').replace('_', '')
                
                # Index by gene name (multiple transcripts per gene)
                index[gene_name_norm].append({
                    'transcript_id': transcript_id,
                    'ensembl_id': ensembl_id,
                    'gene_name': gene_name,
                    'length': len(record.seq)
                })
                
                # Store sequence
                sequences[transcript_id] = str(record.seq)
            
            return dict(index), sequences
            
        except Exception as e:
            print(f"  ⚠️ Error loading GENCODE: {e}")
            return {}, {}
    
    def _load_mirbase(self):
        """
        Load miRBase mature miRNA database
        Returns: (index_dict, sequences_dict)
        """
        index = {}
        sequences = {}
        
        try:
            for record in SeqIO.parse(self.mirbase_mature, "fasta"):
                if 'hsa-' in record.id:  # Only human miRNAs
                    # Normalize ID for flexible matching
                    mirna_id_norm = record.id.upper().replace('-', '').replace('_', '')
                    
                    index[mirna_id_norm] = {
                        'mirna_id': record.id,
                        'description': record.description,
                        'length': len(record.seq)
                    }
                    
                    # Store sequence (convert U to T for DNA representation)
                    sequences[record.id] = str(record.seq).replace('U', 'T')
            
            return index, sequences
            
        except Exception as e:
            print(f"  ⚠️ Error loading miRBase: {e}")
            return {}, {}
        
    def fetch_data(self, gene_id=None, gene_name=None, entity_type='lncRNA', 
                   include_structure=True, need_interactions=False):
        """
        Fetch comprehensive sequence and structure data
        
        Args:
            gene_id: Ensembl ID (e.g., ENSG00000251562)
            gene_name: Gene symbol (e.g., MALAT1)
            entity_type: 'lncRNA' or 'miRNA'
            include_structure: Whether to predict RNA structure
            need_interactions: Whether to get interaction data from other agents
        
        Returns:
            Dictionary with sequence, structure, and analysis results
        """
        print(f"Fetching data for {entity_type}: {gene_name or gene_id}...")
        
        if entity_type.lower() == 'mirna':
            return self._fetch_mirna_data(gene_name, include_structure)
        else:
            return self._fetch_lncrna_data(gene_id, gene_name, include_structure, need_interactions)
    
    def _fetch_lncrna_data(self, gene_id, gene_name, include_structure, need_interactions):
        """Fetch comprehensive lncRNA data"""
        
        # Step 1: Find the lncRNA and get sequence
        sequence_data = self._get_lncrna_sequence(gene_id, gene_name)
        
        if 'error' in sequence_data:
            return sequence_data
        
        sequence = sequence_data['sequence']
        
        # Step 2: Comprehensive sequence analysis
        analysis = self._analyze_lncrna_sequence(sequence, sequence_data)
        
        # Step 3: Structure prediction (if requested and sequence not too long)
        if include_structure and len(sequence) > 0:
            # Predict structure for first 500 nt (to avoid timeout)
            structure_region = sequence[:500] if len(sequence) > 500 else sequence
            
            try:
                from structure_predictor import predict_rna_structure
                structure_info = predict_rna_structure(structure_region)
                analysis['structure'] = structure_info
                analysis['structure_region'] = '5\' 500nt' if len(sequence) > 500 else 'complete'
            except ImportError:
                analysis['structure'] = {'note': 'Structure predictor not available'}
            except Exception as e:
                analysis['structure'] = {'error': f'Structure prediction failed: {str(e)}'}
        
        # Step 4: Get interaction data if requested
        if need_interactions and self.coordinator:
            try:
                interactions = self.coordinator.get_interactions(gene_name or gene_id)
                analysis['interactions'] = interactions
                
                # Predict binding sites if we have miRNA interactions
                if 'mirna_interactions' in interactions:
                    analysis['predicted_binding_sites'] = self._predict_mirna_binding_sites(
                        sequence, 
                        interactions['mirna_interactions']
                    )
            except Exception as e:
                analysis['interactions_note'] = f'Could not fetch interactions: {str(e)}'
        
        print(f"✓ Complete analysis for {sequence_data.get('gene_name', gene_name)} ({len(sequence)} nt)")
        
        return analysis
    
    def _get_lncrna_sequence(self, gene_id, gene_name):
        """
        Get lncRNA sequence from GENCODE or Ensembl API
        Priority: GENCODE by name → GENCODE by ID → Ensembl API
        """
        
        # Try 1: Search GENCODE by gene name
        if gene_name:
            gene_name_norm = gene_name.upper().replace('-', '').replace('_', '')
            
            if gene_name_norm in self.lncrna_index:
                transcripts = self.lncrna_index[gene_name_norm]
                
                # Get longest transcript (canonical)
                longest = max(transcripts, key=lambda x: x['length'])
                
                sequence = self.lncrna_sequences.get(longest['transcript_id'], '')
                
                if sequence:
                    print(f"  ✓ Found in GENCODE: {longest['gene_name']}")
                    return {
                        'source': 'GENCODE',
                        'gene_name': longest['gene_name'],
                        'ensembl_id': longest['ensembl_id'],
                        'transcript_id': longest['transcript_id'],
                        'sequence': sequence,
                        'num_isoforms': len(transcripts),
                        'isoform_lengths': [t['length'] for t in transcripts]
                    }
        
        # Try 2: Search GENCODE by Ensembl ID
        if gene_id:
            for transcripts in self.lncrna_index.values():
                for transcript in transcripts:
                    if gene_id in transcript['ensembl_id']:
                        sequence = self.lncrna_sequences.get(transcript['transcript_id'], '')
                        if sequence:
                            print(f"  ✓ Found in GENCODE by ID: {transcript['gene_name']}")
                            return {
                                'source': 'GENCODE',
                                'gene_name': transcript['gene_name'],
                                'ensembl_id': transcript['ensembl_id'],
                                'transcript_id': transcript['transcript_id'],
                                'sequence': sequence,
                                'num_isoforms': len(transcripts)
                            }
        
        # Try 3: Fallback to Ensembl API
        if gene_id:
            print(f"  → Fetching from Ensembl API...")
            return self._fetch_from_ensembl_api(gene_id)
        
        return {'error': f'lncRNA not found: {gene_name or gene_id}'}
    
    def _fetch_from_ensembl_api(self, gene_id):
        """Fallback: Fetch sequence from Ensembl REST API"""
        
        try:
            url = f"{self.ensembl_url}/sequence/id/{gene_id}"
            headers = {"Content-Type": "application/json"}
            response = requests.get(url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                sequence = data.get('seq', '')
                
                print(f"  ✓ Retrieved from Ensembl API ({len(sequence)} nt)")
                
                return {
                    'source': 'Ensembl_API',
                    'gene_id': gene_id,
                    'sequence': sequence,
                    'note': 'Retrieved via API (gene name not available)'
                }
            else:
                return {'error': f'Ensembl API error: {response.status_code}'}
                
        except Exception as e:
            return {'error': f'API request failed: {str(e)}'}
    
    def _analyze_lncrna_sequence(self, sequence, sequence_data):
        """
        Comprehensive analysis of lncRNA sequence
        Returns all relevant features
        """
        
        seq_upper = sequence.upper()
        length = len(sequence)
        
        # Basic information
        result = {
            'source': sequence_data.get('source'),
            'gene_name': sequence_data.get('gene_name'),
            'gene_id': sequence_data.get('ensembl_id') or sequence_data.get('gene_id'),
            'transcript_id': sequence_data.get('transcript_id'),
            'sequence': sequence,
            'length': length,
        }
        
        # Isoform information (if available)
        if 'num_isoforms' in sequence_data:
            result['num_isoforms'] = sequence_data['num_isoforms']
            if 'isoform_lengths' in sequence_data:
                result['isoform_lengths'] = sequence_data['isoform_lengths']
        
        # Sequence composition
        result['composition'] = self._analyze_composition(seq_upper)
        
        # GC content and interpretation
        result['gc_content'] = result['composition']['gc_content']
        result['gc_interpretation'] = self._interpret_gc_content(result['gc_content'])
        
        # PolyA tail and signals
        polya_info = self._analyze_polya(seq_upper)
        result['has_polyA_tail'] = polya_info['has_tail']
        result['polyA_signals'] = polya_info['signals']
        result['polyA_positions'] = polya_info['positions']
        
        # Repeat analysis
        result['repeats'] = self._analyze_repeats(seq_upper)
        
        # Sequence complexity
        result['complexity'] = self._calculate_complexity(seq_upper)
        
        # ORF (Open Reading Frame) analysis - coding potential
        result['orfs'] = self._find_orfs(seq_upper)
        result['coding_potential'] = result['orfs']['coding_potential']
        result['longest_orf'] = result['orfs']['longest']
        
        # Regulatory motifs
        result['motifs'] = self._find_regulatory_motifs(seq_upper)
        
        # miRNA binding site potential
        result['mirna_binding_potential'] = self._predict_mirna_binding_sites_general(seq_upper)
        
        return result
    
    def _analyze_composition(self, sequence):
        """Analyze nucleotide composition"""
        
        length = len(sequence)
        if length == 0:
            return {'gc_content': 0, 'at_content': 0, 'counts': {}}
        
        counts = {
            'A': sequence.count('A'),
            'T': sequence.count('T'),
            'G': sequence.count('G'),
            'C': sequence.count('C'),
            'N': sequence.count('N')
        }
        
        gc_count = counts['G'] + counts['C']
        at_count = counts['A'] + counts['T']
        
        return {
            'gc_content': round((gc_count / length) * 100, 2),
            'at_content': round((at_count / length) * 100, 2),
            'counts': counts,
            'gc_skew': round((counts['G'] - counts['C']) / (counts['G'] + counts['C'] + 1), 3),
            'at_skew': round((counts['A'] - counts['T']) / (counts['A'] + counts['T'] + 1), 3)
        }
    
    def _interpret_gc_content(self, gc_content):
        """Interpret GC content biologically"""
        
        if gc_content < 35:
            return "Low (AT-rich, may indicate regulatory regions)"
        elif gc_content < 45:
            return "Moderate-low (typical for many lncRNAs)"
        elif gc_content < 55:
            return "Moderate (balanced composition)"
        elif gc_content < 65:
            return "Moderate-high (GC-rich)"
        else:
            return "High (very GC-rich, may indicate CpG islands)"
    
    def _analyze_polya(self, sequence):
        """Analyze poly(A) tail and polyadenylation signals"""
        
        # Check for poly(A) tail (7+ consecutive As)
        polya_pattern = re.compile(r'A{7,}')
        polya_matches = list(polya_pattern.finditer(sequence))
        
        has_tail = len(polya_matches) > 0
        positions = [{'start': m.start(), 'end': m.end(), 'length': m.end() - m.start()} 
                     for m in polya_matches]
        
        # Check for polyadenylation signals (AATAAA, ATTAAA)
        signal_patterns = ['AATAAA', 'ATTAAA', 'AGTAAA', 'TATAAA', 'CATAAA', 'GATAAA']
        signals = []
        
        for signal in signal_patterns:
            matches = [m.start() for m in re.finditer(signal, sequence)]
            if matches:
                signals.append({'signal': signal, 'positions': matches, 'count': len(matches)})
        
        return {
            'has_tail': has_tail,
            'tail_count': len(polya_matches),
            'positions': positions,
            'signals': signals
        }
    
    def _analyze_repeats(self, sequence):
        """Analyze repeat content"""
        
        repeat_types = {
            'homopolymer_A': r'A{4,}',
            'homopolymer_T': r'T{4,}',
            'homopolymer_G': r'G{4,}',
            'homopolymer_C': r'C{4,}',
            'dinucleotide': r'(AT|TA|GC|CG|AG|GA|CT|TC){3,}',
            'simple': r'(.{2,3})\1{2,}'
        }
        
        results = {}
        total_repeat_length = 0
        
        for repeat_name, pattern in repeat_types.items():
            matches = list(re.finditer(pattern, sequence))
            count = len(matches)
            length = sum(m.end() - m.start() for m in matches)
            total_repeat_length += length
            
            results[repeat_name] = {
                'count': count,
                'total_length': length
            }
        
        results['total_repeat_content'] = total_repeat_length
        results['repeat_percentage'] = round((total_repeat_length / len(sequence)) * 100, 2) if len(sequence) > 0 else 0
        
        return results
    
    def _calculate_complexity(self, sequence):
        """Calculate sequence complexity (linguistic complexity)"""
        
        if len(sequence) < 6:
            return 0
        
        # Count unique 6-mers
        kmers = set()
        k = 6
        
        for i in range(len(sequence) - k + 1):
            kmers.add(sequence[i:i+k])
        
        # Maximum possible 6-mers is 4^6 = 4096
        max_possible = min(len(sequence) - k + 1, 4096)
        
        complexity = len(kmers) / max_possible if max_possible > 0 else 0
        
        return {
            'score': round(complexity, 3),
            'interpretation': 'High' if complexity > 0.7 else 'Moderate' if complexity > 0.4 else 'Low',
            'unique_6mers': len(kmers),
            'possible_6mers': max_possible
        }
    
    def _find_orfs(self, sequence):
        """
        Find Open Reading Frames (ORFs) to assess coding potential
        """
        
        start_codon = 'ATG'
        stop_codons = ['TAA', 'TAG', 'TGA']
        
        orfs = []
        
        # Search in all 3 reading frames
        for frame in range(3):
            i = frame
            while i < len(sequence) - 2:
                codon = sequence[i:i+3]
                
                if codon == start_codon:
                    # Found start codon, look for stop
                    j = i + 3
                    while j < len(sequence) - 2:
                        stop_codon = sequence[j:j+3]
                        if stop_codon in stop_codons:
                            orf_length = j - i + 3
                            orfs.append({
                                'start': i,
                                'end': j + 3,
                                'length': orf_length,
                                'frame': frame
                            })
                            break
                        j += 3
                
                i += 3
        
        if orfs:
            longest_orf = max(orf['length'] for orf in orfs)
            
            # Coding potential assessment
            if longest_orf > 300:
                coding_potential = 'High (may encode protein)'
            elif longest_orf > 100:
                coding_potential = 'Medium (short peptide possible)'
            else:
                coding_potential = 'Low (typical for lncRNA)'
        else:
            longest_orf = 0
            coding_potential = 'Very Low (no significant ORFs)'
        
        return {
            'count': len(orfs),
            'longest': longest_orf,
            'coding_potential': coding_potential,
            'orfs': orfs[:10]  # Return top 10 ORFs
        }
    
    def _find_regulatory_motifs(self, sequence):
        """Find important regulatory sequence motifs"""
        
        motifs = {}
        
        # Kozak consensus sequence (translation initiation)
        kozak_pattern = r'[AG]CCATGG'
        kozak_matches = list(re.finditer(kozak_pattern, sequence))
        motifs['kozak'] = {
            'count': len(kozak_matches),
            'positions': [m.start() for m in kozak_matches]
        }
        
        # Polypyrimidine tracts (splicing regulation)
        polypyrimidine_pattern = r'[CT]{10,}'
        polypyr_matches = list(re.finditer(polypyrimidine_pattern, sequence))
        motifs['polypyrimidine_tracts'] = {
            'count': len(polypyr_matches),
            'positions': [m.start() for m in polypyr_matches]
        }
        
        # TATA box (transcription initiation)
        tata_pattern = r'TATA[AT]A[AT]'
        tata_matches = list(re.finditer(tata_pattern, sequence))
        motifs['tata_box'] = {
            'count': len(tata_matches),
            'positions': [m.start() for m in tata_matches]
        }
        
        # GC box (transcription regulation)
        gc_box_pattern = r'GGGCGG'
        gc_matches = list(re.finditer(gc_box_pattern, sequence))
        motifs['gc_box'] = {
            'count': len(gc_matches),
            'positions': [m.start() for m in gc_matches]
        }
        
        return motifs
    
    def _predict_mirna_binding_sites_general(self, sequence):
        """
        Predict potential miRNA binding sites (general scan)
        """
        
        # Common miRNA seed sequences (7-mers)
        common_seeds = {
            'let-7': 'UAAGGCA',
            'miR-21': 'AAAGUGC',
            'miR-155': 'CAUUUUG',
            'miR-17/20': 'GCACUUU'
        }
        
        potential_sites = []
        
        for mirna_family, seed in common_seeds.items():
            # Convert RNA seed to DNA and find complementary sequences
            dna_seed = seed.replace('U', 'T')
            
            # Reverse complement for binding
            complement = str.maketrans('ATCG', 'TAGC')
            target = dna_seed.translate(complement)[::-1]
            
            # Search for target sites
            positions = [m.start() for m in re.finditer(target, sequence)]
            
            if positions:
                potential_sites.append({
                    'mirna_family': mirna_family,
                    'seed_sequence': seed,
                    'count': len(positions),
                    'positions': positions[:5]  # Show first 5
                })
        
        return {
            'total_potential_sites': sum(site['count'] for site in potential_sites),
            'sites_by_family': potential_sites
        }
    
    def _fetch_mirna_data(self, mirna_name, include_structure):
        """
        Fetch comprehensive miRNA data from miRBase
        """
        
        if not mirna_name:
            return {'error': 'No miRNA name provided'}
        
        # Normalize miRNA name for search
        mirna_norm = mirna_name.upper().replace('-', '').replace('_', '')
        
        # Search in miRBase index
        mirna_entry = None
        mirna_id_found = None
        
        for mir_id_norm, data in self.mirna_index.items():
            if mirna_norm in mir_id_norm:
                mirna_entry = data
                mirna_id_found = data['mirna_id']
                break
        
        if not mirna_entry:
            return {
                'error': f'miRNA not found: {mirna_name}',
                'note': 'Check exact miRNA name (e.g., hsa-miR-21-5p)',
                'suggestion': 'Use format: hsa-miR-XXX-5p or hsa-miR-XXX-3p'
            }
        
        # Get mature sequence
        mature_seq = self.mirna_sequences.get(mirna_id_found, '')
        
        if not mature_seq:
            return {'error': f'Sequence not found for {mirna_id_found}'}
        
        # Build result
        result = {
            'source': 'miRBase',
            'mirna_name': mirna_name,
            'mirbase_id': mirna_id_found,
            'mature_sequence': mature_seq,
            'length': len(mature_seq),
        }
        
        # Comprehensive miRNA analysis
        result.update(self._analyze_mirna_sequence(mature_seq))
        
        # Get precursor/hairpin if available
        hairpin_data = self._get_mirna_hairpin(mirna_id_found)
        if hairpin_data:
            result['precursor'] = hairpin_data
            
            # Structure prediction on hairpin
            if include_structure and 'sequence' in hairpin_data:
                try:
                    from structure_predictor import predict_rna_structure
                    structure_info = predict_rna_structure(hairpin_data['sequence'])
                    result['hairpin_structure'] = structure_info
                except ImportError:
                    result['hairpin_structure'] = {'note': 'Structure predictor not available'}
                except Exception as e:
                    result['hairpin_structure'] = {'error': str(e)}
        
        print(f"✓ Complete analysis for {mirna_id_found}")
        
        return result
    
    def _analyze_mirna_sequence(self, sequence):
        """Analyze mature miRNA sequence properties"""
        
        seq_upper = sequence.upper()
        length = len(seq_upper)
        
        analysis = {}
        
        # Seed sequence (nucleotides 2-8) - critical for target recognition
        if length >= 8:
            analysis['seed_sequence'] = seq_upper[1:8]
            analysis['seed_type'] = '7mer-m8'  # Standard seed type
        else:
            analysis['seed_sequence'] = None
        
        # GC content
        gc_count = seq_upper.count('G') + seq_upper.count('C')
        analysis['gc_content'] = round((gc_count / length) * 100, 2) if length > 0 else 0
        
        # Nucleotide composition
        analysis['composition'] = {
            'A': seq_upper.count('A'),
            'T': seq_upper.count('T'),
            'G': seq_upper.count('G'),
            'C': seq_upper.count('C')
        }
        
        # Sequence properties
        analysis['has_uracil'] = False  # We convert to DNA, original has U
        
        # 5' nucleotide (important for AGO loading)
        analysis['five_prime_nucleotide'] = seq_upper[0] if length > 0 else None
        analysis['ago_preference'] = self._predict_ago_preference(seq_upper[0] if length > 0 else None)
        
        # Calculate theoretical Tm (melting temperature) - simplified
        analysis['theoretical_tm'] = self._calculate_mirna_tm(seq_upper)
        
        return analysis
    
    def _predict_ago_preference(self, five_prime_nt):
        """Predict Argonaute protein preference based on 5' nucleotide"""
        
        if not five_prime_nt:
            return "Unknown"
        
        # Known AGO preferences
        if five_prime_nt == 'T':  # U in RNA
            return "AGO1 (preferred) - most common miRNA loading"
        elif five_prime_nt == 'A':
            return "AGO2 (preferred) - associated with slicing activity"
        elif five_prime_nt == 'C':
            return "AGO3 (moderate preference)"
        else:  # G
            return "No strong preference"
    
    def _calculate_mirna_tm(self, sequence):
        """Calculate theoretical melting temperature (simplified)"""
        
        if len(sequence) == 0:
            return 0
        
        # Simplified Tm calculation for short sequences
        a_count = sequence.count('A')
        t_count = sequence.count('T')
        g_count = sequence.count('G')
        c_count = sequence.count('C')
        
        # For sequences < 14 nt: Tm = 2(A+T) + 4(G+C)
        # For longer: more complex formula
        if len(sequence) < 14:
            tm = 2 * (a_count + t_count) + 4 * (g_count + c_count)
        else:
            tm = 64.9 + 41 * (g_count + c_count - 16.4) / len(sequence)
        
        return round(tm, 1)
    
    def _get_mirna_hairpin(self, mirna_id):
        """
        Get precursor/hairpin sequence for a mature miRNA
        """
        
        if not os.path.exists(self.mirbase_hairpin):
            return None
        
        try:
            # Hairpin IDs are like "hsa-mir-21" (lowercase mir, no -5p/-3p)
            # Convert mature ID: hsa-miR-21-5p → hsa-mir-21
            hairpin_search = mirna_id.replace('miR', 'mir')
            
            # Remove -5p, -3p, -1, -2 suffixes
            hairpin_search = re.sub(r'-[35]p$', '', hairpin_search)
            hairpin_search = re.sub(r'-\d+$', '', hairpin_search)
            
            # Search in hairpin file
            for record in SeqIO.parse(self.mirbase_hairpin, "fasta"):
                if hairpin_search in record.id:
                    return {
                        'hairpin_id': record.id,
                        'sequence': str(record.seq).replace('U', 'T'),
                        'length': len(record.seq),
                        'description': record.description
                    }
            
            return None
            
        except Exception as e:
            return {'error': f'Could not load hairpin: {str(e)}'}
    
    def _predict_mirna_binding_sites(self, lncrna_sequence, mirna_interactions):
        """
        Predict specific miRNA binding sites on lncRNA sequence
        Called when interaction data is available
        
        Args:
            lncrna_sequence: Full lncRNA sequence
            mirna_interactions: List of miRNAs that interact (from InteractionAgent)
        
        Returns:
            Dictionary of predicted binding sites
        """
        
        binding_sites = []
        
        for interaction in mirna_interactions[:10]:  # Analyze top 10 miRNAs
            mirna_name = interaction.get('partner')
            
            # Get miRNA seed sequence
            mirna_norm = mirna_name.upper().replace('-', '').replace('_', '')
            
            mirna_data = None
            for mir_id_norm, data in self.mirna_index.items():
                if mirna_norm in mir_id_norm:
                    mirna_id = data['mirna_id']
                    mirna_seq = self.mirna_sequences.get(mirna_id)
                    
                    if mirna_seq and len(mirna_seq) >= 8:
                        seed = mirna_seq[1:8]  # Seed region (nt 2-8)
                        
                        # Find complementary sites in lncRNA
                        complement = str.maketrans('ATCG', 'TAGC')
                        target = seed.translate(complement)[::-1]
                        
                        # Search for binding sites
                        positions = []
                        for match in re.finditer(target, lncrna_sequence.upper()):
                            positions.append({
                                'position': match.start(),
                                'site_sequence': lncrna_sequence[match.start():match.start()+7],
                                'match_type': '7mer-m8'
                            })
                        
                        if positions:
                            binding_sites.append({
                                'mirna': mirna_name,
                                'seed_sequence': seed,
                                'binding_sites': positions[:5],  # Top 5 sites
                                'total_sites': len(positions),
                                'confidence': interaction.get('confidence', 0.5)
                            })
                    
                    break
        
        return {
            'mirnas_analyzed': len(mirna_interactions[:10]),
            'mirnas_with_sites': len(binding_sites),
            'binding_sites': binding_sites
        }
    
    def get_sequence_only(self, gene_id=None, gene_name=None, entity_type='lncRNA'):
        """
        Quick method to get just the sequence without full analysis
        Useful for other agents that need sequence data
        
        Args:
            gene_id: Ensembl ID
            gene_name: Gene name
            entity_type: 'lncRNA' or 'miRNA'
        
        Returns:
            Sequence string or None
        """
        
        if entity_type.lower() == 'mirna':
            mirna_norm = gene_name.upper().replace('-', '').replace('_', '')
            
            for mir_id_norm, data in self.mirna_index.items():
                if mirna_norm in mir_id_norm:
                    return self.mirna_sequences.get(data['mirna_id'])
            
            return None
        
        else:  # lncRNA
            # Try gene name first
            if gene_name:
                gene_name_norm = gene_name.upper().replace('-', '').replace('_', '')
                
                if gene_name_norm in self.lncrna_index:
                    transcripts = self.lncrna_index[gene_name_norm]
                    longest = max(transcripts, key=lambda x: x['length'])
                    return self.lncrna_sequences.get(longest['transcript_id'])
            
            # Try Ensembl API
            if gene_id:
                result = self._fetch_from_ensembl_api(gene_id)
                return result.get('sequence')
            
            return None
    
    def search_by_partial_name(self, partial_name, entity_type='lncRNA', limit=10):
        """
        Search for genes/miRNAs by partial name match
        Useful for fuzzy searching
        
        Args:
            partial_name: Partial gene/miRNA name
            entity_type: 'lncRNA' or 'miRNA'
            limit: Maximum results to return
        
        Returns:
            List of matching entries
        """
        
        partial_norm = partial_name.upper().replace('-', '').replace('_', '')
        matches = []
        
        if entity_type.lower() == 'mirna':
            for mir_id_norm, data in self.mirna_index.items():
                if partial_norm in mir_id_norm:
                    matches.append({
                        'mirna_id': data['mirna_id'],
                        'length': data['length']
                    })
                    
                    if len(matches) >= limit:
                        break
        
        else:  # lncRNA
            for gene_norm, transcripts in self.lncrna_index.items():
                if partial_norm in gene_norm:
                    matches.append({
                        'gene_name': transcripts[0]['gene_name'],
                        'ensembl_id': transcripts[0]['ensembl_id'],
                        'num_isoforms': len(transcripts)
                    })
                    
                    if len(matches) >= limit:
                        break
        
        return matches
    
    def get_database_stats(self):
        """
        Get statistics about loaded databases
        Useful for debugging and system status
        """
        
        stats = {
            'gencode': {
                'unique_genes': len(self.lncrna_index),
                'total_transcripts': sum(len(transcripts) for transcripts in self.lncrna_index.values()),
                'sequences_loaded': len(self.lncrna_sequences),
                'file_path': self.gencode_fasta,
                'status': 'Loaded' if self.lncrna_index else 'Not available'
            },
            'mirbase': {
                'human_mirnas': len(self.mirna_index),
                'sequences_loaded': len(self.mirna_sequences),
                'file_path': self.mirbase_mature,
                'status': 'Loaded' if self.mirna_index else 'Not available'
            }
        }
        
        return stats
    
    def validate_sequence(self, sequence):
        """
        Validate if a sequence is valid nucleotide sequence
        
        Returns:
            (is_valid, error_message)
        """
        
        if not sequence:
            return False, "Empty sequence"
        
        valid_nucleotides = set('ATCGNU')
        seq_upper = sequence.upper()
        
        invalid_chars = set(seq_upper) - valid_nucleotides
        
        if invalid_chars:
            return False, f"Invalid characters found: {invalid_chars}"
        
        return True, "Valid sequence"
    
    def compare_sequences(self, seq1_id, seq2_id, entity_type='lncRNA'):
        """
        Compare two sequences (useful for isoform comparison)
        
        Returns:
            Comparison statistics
        """
        
        seq1 = self.get_sequence_only(gene_id=seq1_id, entity_type=entity_type)
        seq2 = self.get_sequence_only(gene_id=seq2_id, entity_type=entity_type)
        
        if not seq1 or not seq2:
            return {'error': 'One or both sequences not found'}
        
        # Basic comparison
        comparison = {
            'seq1_length': len(seq1),
            'seq2_length': len(seq2),
            'length_difference': abs(len(seq1) - len(seq2)),
            'identical': seq1 == seq2
        }
        
        # Calculate similarity (simple approach)
        if len(seq1) == len(seq2):
            matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
            comparison['similarity_percentage'] = round((matches / len(seq1)) * 100, 2)
        else:
            comparison['similarity_percentage'] = None
            comparison['note'] = 'Different lengths - detailed alignment needed'
        
        return comparison
    
    def export_sequence(self, gene_id=None, gene_name=None, entity_type='lncRNA', 
                       format='fasta'):
        """
        Export sequence in specified format
        
        Args:
            format: 'fasta', 'raw', or 'genbank'
        
        Returns:
            Formatted string
        """
        
        data = self.fetch_data(gene_id=gene_id, gene_name=gene_name, 
                              entity_type=entity_type, include_structure=False)
        
        if 'error' in data:
            return data['error']
        
        sequence = data.get('sequence', '')
        
        if format == 'fasta':
            header = f">{data.get('gene_name') or gene_id} {data.get('gene_id', '')} {len(sequence)}nt"
            
            # Format sequence in 60 character lines
            formatted_seq = '\n'.join([sequence[i:i+60] for i in range(0, len(sequence), 60)])
            
            return f"{header}\n{formatted_seq}"
        
        elif format == 'raw':
            return sequence
        
        elif format == 'genbank':
            # Simplified GenBank format
            gene_name_str = data.get('gene_name', 'Unknown')
            gene_id_str = data.get('gene_id', 'Unknown')
            seq_length = len(sequence)
            
            genbank_output = f"""LOCUS       {gene_name_str:16s} {seq_length:11d} bp    RNA     linear
DEFINITION  {gene_name_str} long non-coding RNA
ACCESSION   {gene_id_str}
FEATURES             Location/Qualifiers
     gene            1..{seq_length}
                     /gene="{gene_name_str}"
ORIGIN
{self._format_genbank_sequence(sequence)}
//"""
            
            return genbank_output
        
        return sequence
    
    def _format_genbank_sequence(self, sequence):
        """Format sequence in GenBank style (60 chars per line with position)"""
        
        lines = []
        for i in range(0, len(sequence), 60):
            chunk = sequence[i:i+60]
            # Split into 10-char groups
            formatted = ' '.join([chunk[j:j+10] for j in range(0, len(chunk), 10)])
            lines.append(f"{i+1:9d} {formatted}")
        
        return '\n'.join(lines)
    
    def get_exon_structure(self, gene_id):
            """
            Get exon structure from Ensembl API
            (Structure at gene level, not sequence structure)
            """

            if not gene_id:
                return {'error': 'No gene ID provided'}

            try:
                url = f"{self.ensembl_url}/lookup/id/{gene_id}?expand=1"
                headers = {"Content-Type": "application/json"}
                response = requests.get(url, headers=headers, timeout=30)

                if response.status_code == 200:
                    data = response.json()
                    transcripts = data.get('Transcript', [])

                    if transcripts:
                        transcript = transcripts[0]
                        exons = transcript.get('Exon', [])

                        exon_info = []
                        for exon in exons:
                            exon_info.append({
                                'exon_id': exon.get('id'),
                                'start': exon.get('start'),
                                'end': exon.get('end'),
                                'length': exon.get('end') - exon.get('start') + 1
                            })

                        return {
                            'num_exons': len(exons),
                            'exons': exon_info,
                            'transcript_id': transcript.get('id'),
                            'biotype': transcript.get('biotype')
                        }

                return {'error': f'Could not fetch exon structure: {response.status_code}'}

            except Exception as e:
                return {'error': f'API request failed: {str(e)}'}

        def __repr__(self):
            """String representation of agent status"""

            lncrna_count = len(self.lncrna_index)
            lncrna_seq_count = len(self.lncrna_sequences)
            mirna_count = len(self.mirna_index)
            is_ready = 'Ready' if self.lncrna_index and self.mirna_index else 'Databases not loaded'

            return f"""SequenceStructureAgent(
        GENCODE: {lncrna_count} genes, {lncrna_seq_count} sequences
        miRBase: {mirna_count} human miRNAs
        Status: {is_ready}
    )"""


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("INITIALIZING SequenceStructureAgent")
    print("="*80)
    
    agent = SequenceStructureAgent()
    
    print("\n" + "="*80)
    print("DATABASE STATISTICS")
    print("="*80)
    stats = agent.get_database_stats()
    
    for db_name, db_stats in stats.items():
        print(f"\n{db_name.upper()}:")
        for key, value in db_stats.items():
            print(f"  {key}: {value}")
    
    print("\n" + "="*80)
    print("TEST 1: Fetching MALAT1")
    print("="*80)
    result = agent.fetch_data(gene_name='MALAT1', include_structure=False)
    
    if 'error' not in result:
        print(f"✓ Gene: {result.get('gene_name')}")
        print(f"✓ Source: {result.get('source')}")
        print(f"✓ Length: {result.get('length'):,} nt")
        print(f"✓ GC content: {result.get('gc_content')}%")
        print(f"✓ Coding potential: {result.get('coding_potential')}")
        print(f"✓ Number of isoforms: {result.get('num_isoforms')}")
    else:
        print(f"✗ Error: {result['error']}")
    
    print("\n" + "="*80)
    print("TEST 2: Fetching miR-21")
    print("="*80)
    result = agent.fetch_data(gene_name='hsa-miR-21-5p', entity_type='miRNA', include_structure=False)
    
    if 'error' not in result:
        print(f"✓ miRNA: {result.get('mirbase_id')}")
        print(f"✓ Length: {result.get('length')} nt")
        print(f"✓ Seed sequence: {result.get('seed_sequence')}")
        print(f"✓ 5' nucleotide: {result.get('five_prime_nucleotide')}")
        print(f"✓ AGO preference: {result.get('ago_preference')}")
    else:
        print(f"✗ Error: {result['error']}")
    
    print("\n" + "="*80)
    print("AGENT STATUS")
    print("="*80)
    print(agent)
    
    print("\n✓ All tests completed!")
    
    
    
        