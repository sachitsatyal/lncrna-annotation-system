"""
StructurePredictor - ViennaRNA wrapper for RNA secondary structure prediction

Provides easy-to-use interface for:
- Minimum Free Energy (MFE) structure prediction
- Partition function calculations
- Base pairing probabilities
- Structure visualization in dot-bracket notation
"""

import RNA
import re
from typing import Dict, List, Tuple, Optional


class StructurePredictor:
    """
    Wrapper for ViennaRNA package
    Handles RNA secondary structure prediction and analysis
    """
    
    def __init__(self, temperature=37.0, dangles=2):
        """
        Initialize structure predictor
        
        Args:
            temperature: Temperature in Celsius (default: 37.0)
            dangles: Dangle model (0, 1, 2, or 3) - default: 2
        """
        self.temperature = temperature
        self.dangles = dangles
        
        # Set ViennaRNA parameters
        RNA.cvar.temperature = temperature
        RNA.cvar.dangles = dangles
    
    def predict_structure(self, sequence: str, method='mfe') -> Dict:
        """
        Predict RNA secondary structure
        
        Args:
            sequence: RNA or DNA sequence
            method: 'mfe' (minimum free energy) or 'pf' (partition function)
        
        Returns:
            Dictionary with structure, energy, and analysis
        """
        
        # Validate sequence
        is_valid, error = self._validate_sequence(sequence)
        if not is_valid:
            return {'error': error}
        
        # Convert DNA to RNA (T -> U)
        rna_seq = sequence.upper().replace('T', 'U')
        
        if method == 'mfe':
            return self._predict_mfe(rna_seq)
        elif method == 'pf':
            return self._predict_partition_function(rna_seq)
        else:
            return {'error': f'Unknown method: {method}'}
    
    def _predict_mfe(self, rna_sequence: str) -> Dict:
        """
        Predict Minimum Free Energy structure
        """
        
        try:
            # Create fold compound
            fc = RNA.fold_compound(rna_sequence)
            
            # Compute MFE structure
            (structure, mfe) = fc.mfe()
            
            # Analyze structure
            analysis = self._analyze_structure(rna_sequence, structure, mfe)
            
            return {
                'method': 'MFE',
                'sequence': rna_sequence,
                'length': len(rna_sequence),
                'structure': structure,
                'dot_bracket': structure,
                'mfe': round(mfe, 2),
                'mfe_per_nt': round(mfe / len(rna_sequence), 4),
                'temperature': self.temperature,
                'analysis': analysis
            }
            
        except Exception as e:
            return {'error': f'MFE prediction failed: {str(e)}'}
    
    def _predict_partition_function(self, rna_sequence: str) -> Dict:
        """
        Predict structure using partition function
        Provides ensemble free energy and base pairing probabilities
        """
        
        try:
            # Create fold compound
            fc = RNA.fold_compound(rna_sequence)
            
            # Compute partition function
            (structure, ensemble_energy) = fc.pf()
            
            # Also get MFE for comparison
            (mfe_structure, mfe) = fc.mfe()
            
            # Get base pairing probability matrix
            bpp = fc.bpp()
            
            # Analyze
            analysis = self._analyze_structure(rna_sequence, structure, ensemble_energy)
            
            # Find highly probable pairs
            probable_pairs = self._extract_probable_pairs(bpp, threshold=0.5)
            
            return {
                'method': 'Partition Function',
                'sequence': rna_sequence,
                'length': len(rna_sequence),
                'structure': structure,
                'dot_bracket': structure,
                'ensemble_free_energy': round(ensemble_energy, 2),
                'mfe': round(mfe, 2),
                'mfe_structure': mfe_structure,
                'energy_difference': round(abs(ensemble_energy - mfe), 2),
                'temperature': self.temperature,
                'probable_pairs': probable_pairs,
                'analysis': analysis
            }
            
        except Exception as e:
            return {'error': f'Partition function prediction failed: {str(e)}'}
    
    def _analyze_structure(self, sequence: str, structure: str, energy: float) -> Dict:
        """
        Analyze predicted secondary structure
        """
        
        # Count structural elements
        stems = structure.count('(')  # Base pairs
        unpaired = structure.count('.')
        
        # Identify loops
        hairpin_loops = self._count_hairpin_loops(structure)
        bulges = self._count_bulges(structure)
        internal_loops = self._count_internal_loops(structure)
        
        # Calculate structural metrics
        base_pair_percentage = round((stems * 2 / len(sequence)) * 100, 2)
        
        # Stability assessment
        stability = self._assess_stability(energy, len(sequence))
        
        # Identify stems (helices)
        stem_info = self._identify_stems(structure)
        
        return {
            'base_pairs': stems,
            'unpaired_bases': unpaired,
            'base_pair_percentage': base_pair_percentage,
            'hairpin_loops': hairpin_loops,
            'bulges': bulges,
            'internal_loops': internal_loops,
            'stability': stability,
            'stems': stem_info,
            'structural_complexity': self._calculate_structural_complexity(structure)
        }
    
    def _count_hairpin_loops(self, structure: str) -> int:
        """
        Count hairpin loops (stem-loop structures)
        Pattern: (((...)))
        """
        count = 0
        i = 0
        
        while i < len(structure):
            if structure[i] == '(':
                # Look for pattern: (...) or ((..))
                j = i + 1
                while j < len(structure) and structure[j] == '(':
                    j += 1
                
                # Now we're at dots or closing
                dot_start = j
                while j < len(structure) and structure[j] == '.':
                    j += 1
                
                # Check if we have closing brackets
                if j < len(structure) and structure[j] == ')':
                    if dot_start < j:  # There were unpaired bases
                        count += 1
            i += 1
        
        return count
    
    def _count_bulges(self, structure: str) -> int:
        """
        Count bulge loops (unpaired region on one side of helix)
        """
        # Simplified bulge detection
        bulge_pattern = r'\(+\.+\(|\)+\.+\)'
        return len(re.findall(bulge_pattern, structure))
    
    def _count_internal_loops(self, structure: str) -> int:
        """
        Count internal loops (unpaired regions on both sides)
        """
        # Simplified internal loop detection
        internal_pattern = r'\(+\.+\)+\.+\(+\.+\)'
        return len(re.findall(internal_pattern, structure))
    
    def _identify_stems(self, structure: str) -> List[Dict]:
        """
        Identify stem regions (continuous base-paired helices)
        """
        stems = []
        i = 0
        
        while i < len(structure):
            if structure[i] == '(':
                start = i
                stem_length = 0
                
                # Count consecutive opening brackets
                while i < len(structure) and structure[i] == '(':
                    stem_length += 1
                    i += 1
                
                if stem_length >= 3:  # Only report stems of 3+ bp
                    stems.append({
                        'start': start,
                        'length': stem_length,
                        'type': 'helix'
                    })
            else:
                i += 1
        
        return stems
    
    def _calculate_structural_complexity(self, structure: str) -> str:
        """
        Assess overall structural complexity
        """
        
        # Count transitions between paired/unpaired
        transitions = 0
        for i in range(len(structure) - 1):
            if (structure[i] in '()' and structure[i+1] == '.') or \
               (structure[i] == '.' and structure[i+1] in '()'):
                transitions += 1
        
        complexity_score = transitions / len(structure) if len(structure) > 0 else 0
        
        if complexity_score > 0.5:
            return "High (many structural elements)"
        elif complexity_score > 0.3:
            return "Moderate (mixed structure)"
        else:
            return "Low (mostly paired or unpaired)"
    
    def _assess_stability(self, energy: float, length: int) -> str:
        """
        Assess thermodynamic stability based on MFE
        """
        
        mfe_per_nt = energy / length
        
        if mfe_per_nt < -0.5:
            return "Very stable (strong folding)"
        elif mfe_per_nt < -0.3:
            return "Stable (favorable folding)"
        elif mfe_per_nt < -0.1:
            return "Moderately stable"
        else:
            return "Unstable (weak folding)"
    
    def _extract_probable_pairs(self, bpp, threshold=0.5) -> List[Dict]:
        """
        Extract base pairs with high probability from BPP matrix
        """
        
        probable = []
        
        # bpp is a list of base pairing probabilities
        for pair in bpp:
            if pair[2] >= threshold:  # pair = (i, j, probability)
                probable.append({
                    'i': pair[0],
                    'j': pair[1],
                    'probability': round(pair[2], 3)
                })
        
        # Sort by probability
        probable.sort(key=lambda x: x['probability'], reverse=True)
        
        return probable[:20]  # Return top 20
    
    def _validate_sequence(self, sequence: str) -> Tuple[bool, Optional[str]]:
        """
        Validate RNA/DNA sequence
        """
        
        if not sequence:
            return False, "Empty sequence"
        
        valid_chars = set('ATCGUNatcgun')
        invalid = set(sequence) - valid_chars
        
        if invalid:
            return False, f"Invalid characters: {invalid}"
        
        if len(sequence) < 10:
            return False, "Sequence too short (minimum 10 nt)"
        
        if len(sequence) > 10000:
            return False, "Sequence too long (maximum 10,000 nt for structure prediction)"
        
        return True, None
    
    def visualize_structure(self, sequence: str, structure: str, width=60) -> str:
        """
        Create ASCII visualization of structure aligned with sequence
        
        Args:
            sequence: RNA sequence
            structure: Dot-bracket notation
            width: Characters per line
        
        Returns:
            Multi-line string with aligned sequence and structure
        """
        
        if len(sequence) != len(structure):
            return "Error: Sequence and structure lengths don't match"
        
        lines = []
        
        for i in range(0, len(sequence), width):
            seq_chunk = sequence[i:i+width]
            struct_chunk = structure[i:i+width]
            
            # Add position marker
            lines.append(f"{i+1:6d}  {seq_chunk}")
            lines.append(f"        {struct_chunk}")
            lines.append("")  # Blank line
        
        return '\n'.join(lines)
    
    def compare_structures(self, seq1: str, seq2: str) -> Dict:
        """
        Compare structures of two related sequences
        Useful for comparing isoforms or variants
        """
        
        result1 = self.predict_structure(seq1, method='mfe')
        result2 = self.predict_structure(seq2, method='mfe')
        
        if 'error' in result1 or 'error' in result2:
            return {'error': 'One or both predictions failed'}
        
        return {
            'seq1': {
                'length': result1['length'],
                'mfe': result1['mfe'],
                'base_pairs': result1['analysis']['base_pairs']
            },
            'seq2': {
                'length': result2['length'],
                'mfe': result2['mfe'],
                'base_pairs': result2['analysis']['base_pairs']
            },
            'comparison': {
                'length_difference': abs(result1['length'] - result2['length']),
                'mfe_difference': round(abs(result1['mfe'] - result2['mfe']), 2),
                'base_pair_difference': abs(result1['analysis']['base_pairs'] - result2['analysis']['base_pairs'])
            }
        }


# Convenience function for quick predictions
def predict_rna_structure(sequence: str, method='mfe', temperature=37.0) -> Dict:
    """
    Quick function for RNA structure prediction
    
    Args:
        sequence: RNA or DNA sequence
        method: 'mfe' or 'pf'
        temperature: Temperature in Celsius
    
    Returns:
        Structure prediction results
    """
    
    predictor = StructurePredictor(temperature=temperature)
    return predictor.predict_structure(sequence, method=method)


# Example usage
if __name__ == "__main__":
    print("="*80)
    print("STRUCTURE PREDICTOR TEST")
    print("="*80)
    
    # Test sequence (let-7a hairpin)
    test_seq = "UGAGGUAGUAGGUUGUAUAGUUUUAGGGUCACACCCACCACUGGGAGAUAACUAUACAAUCUACUGUCUUUCC"
    
    print(f"\nTest sequence (let-7a hairpin):")
    print(f"Length: {len(test_seq)} nt")
    print(f"Sequence: {test_seq[:50]}...")
    
    # Predict structure
    print("\n" + "-"*80)
    print("MFE STRUCTURE PREDICTION")
    print("-"*80)
    
    result = predict_rna_structure(test_seq, method='mfe')
    
    if 'error' not in result:
        print(f"\nStructure: {result['structure']}")
        print(f"MFE: {result['mfe']:.2f} kcal/mol")
        print(f"MFE per nt: {result['mfe_per_nt']:.4f} kcal/mol/nt")
        print(f"Stability: {result['analysis']['stability']}")
        print(f"\nStructural elements:")
        print(f"  Base pairs: {result['analysis']['base_pairs']}")
        print(f"  Hairpin loops: {result['analysis']['hairpin_loops']}")
        print(f"  Stems: {len(result['analysis']['stems'])}")
        
        # Visualize
        print("\n" + "-"*80)
        print("STRUCTURE VISUALIZATION")
        print("-"*80)
        predictor = StructurePredictor()
        viz = predictor.visualize_structure(test_seq, result['structure'], width=60)
        print(viz)
    else:
        print(f"Error: {result['error']}")
    
    print("\n✓ Structure predictor test completed!")