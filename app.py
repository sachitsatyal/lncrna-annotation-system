"""
Enhanced lncRNA Functional Annotation System - Streamlit Web App
Version 2.0 - With Structure Prediction & Intent Detection
"""

import streamlit as st
import sys
import os

# Add src to path
sys.path.append('./src')
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import with error handling
try:
    from complete_system import CompleteLncRNASystem
    import networkx as nx
    import matplotlib.pyplot as plt
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.info("Please ensure all dependencies are installed: pip install -r requirements.txt")
    st.stop()

# Page config
st.set_page_config(
    page_title="lncRNA Annotation System", 
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .stAlert > div {
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize system (cached)
@st.cache_resource
def init_system():
    """Initialize the complete system with caching"""
    try:
        return CompleteLncRNASystem(groq_api_key=st.secrets["GROQ_API_KEY"])
    except Exception as e:
        st.error(f"Failed to initialize system: {e}")
        return None

# Title
st.markdown('<h1 class="main-header">🧬 lncRNA Functional Annotation System</h1>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #666; margin-bottom: 2rem;'>
    <p style='font-size: 1.2rem;'>Multi-Agent AI System with Structure Prediction & Knowledge Graph Analysis</p>
</div>
""", unsafe_allow_html=True)

# Sidebar - Enhanced
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/dna-helix.png", width=80)
    st.header("📊 System Information")
    
    # System status with real-time check
    system = init_system()
    
    if system:
        with st.expander("🔍 Database Status", expanded=True):
            try:
                status = system.get_system_status()
                seq_info = status['agents']['SequenceStructureAgent']
                
                st.metric("📚 GENCODE Genes", f"{seq_info['gencode_genes']:,}", 
                         help="Total unique lncRNA genes")
                st.metric("🧬 GENCODE Sequences", f"{seq_info['gencode_sequences']:,}",
                         help="Total transcript sequences")
                st.metric("🎯 miRBase miRNAs", f"{seq_info['mirbase_mirnas']:,}",
                         help="Human mature miRNAs")
                
                int_info = status['agents']['InteractionAgent']
                db_status = "✅ Loaded" if int_info['data_loaded'] else "⚠️ Mock Data"
                st.info(f"**NPInter Database:** {db_status}")
                
            except Exception as e:
                st.warning(f"Could not fetch status: {e}")
    
    st.markdown("---")
    
    # Capabilities
    with st.expander("⚡ Capabilities", expanded=False):
        st.markdown("""
        ✅ **Sequence Analysis**
        - 20,282 lncRNAs from GENCODE v46
        - Full nucleotide sequences
        - ORF detection & motif analysis
        
        ✅ **Structure Prediction**
        - ViennaRNA secondary structure
        - MFE calculations
        - Hairpin/stem-loop detection
        
        ✅ **Interaction Analysis**
        - Protein partners (NPInter)
        - miRNA interactions
        - Confidence scoring
        
        ✅ **Genomic Context**
        - Chromosomal location
        - Expression patterns
        - Transcript isoforms
        
        ✅ **Smart Query Understanding**
        - Intent detection
        - Focused responses
        - Reverse lookups
        """)
    
    st.markdown("---")
    
    # Example queries
    st.subheader("💡 Example Queries")
    
    examples = {
        "Structure": [
            "What is the secondary structure of MALAT1?",
            "Show me the hairpin of miR-21"
        ],
        "Energy": [
            "What is the MFE of XIST?",
            "How stable is NEAT1's structure?"
        ],
        "Sequence": [
            "Give me the sequence of H19",
            "What is the seed sequence of miR-155?"
        ],
        "Location": [
            "Where is HOTAIR located?",
            "What chromosome is MEG3 on?"
        ],
        "Interactions": [
            "What proteins does DANCR interact with?",
            "Which lncRNAs are targeted by miR-21?"
        ]
    }
    
    for category, queries in examples.items():
        with st.expander(f"🔹 {category}", expanded=False):
            for q in queries:
                if st.button(q, key=q, use_container_width=True):
                    st.session_state['auto_query'] = q
    
    st.markdown("---")
    st.caption("💡 Click any example to auto-fill")

# Main content area
col1, col2 = st.columns([3, 1])

with col1:
    # Auto-fill from sidebar if clicked
    default_query = st.session_state.get('auto_query', '')
    
    query = st.text_input(
        "🔍 Ask your question:",
        value=default_query,
        placeholder="e.g., What is the secondary structure of MALAT1?",
        help="Ask about sequences, structures, interactions, or genomic locations",
        key='main_query'
    )
    
    # Clear the auto-query after use
    if 'auto_query' in st.session_state:
        del st.session_state['auto_query']

with col2:
    st.markdown("<br>", unsafe_allow_html=True)  # Spacing
    analyze_button = st.button("🚀 Analyze", type="primary", use_container_width=True)

# Process query
if analyze_button:
    if not query:
        st.warning("⚠️ Please enter a query above")
    elif not system:
        st.error("❌ System not initialized. Check your API key configuration.")
    else:
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Understanding
            status_text.text("🤖 Understanding your query...")
            progress_bar.progress(20)
            
            # Step 2: Processing
            status_text.text("🔄 Gathering data from agents...")
            progress_bar.progress(40)
            
            result = system.process_query(query)
            
            # Step 3: Building graph
            status_text.text("🕸️ Building knowledge graph...")
            progress_bar.progress(70)
            
            # Step 4: Generating answer
            status_text.text("💬 Generating answer...")
            progress_bar.progress(90)
            
            # Complete
            progress_bar.progress(100)
            status_text.empty()
            progress_bar.empty()
            
            # Create tabs for organized results
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "💬 Answer", 
                "🕸️ Knowledge Graph", 
                "🔬 Detailed Analysis",
                "📊 Raw Data",
                "ℹ️ Query Info"
            ])
            
            # TAB 1: ANSWER
            with tab1:
                st.markdown("### 💬 AI-Generated Answer")
                
                # Show intent badge
                intent = result.get('intent', 'general')
                intent_colors = {
                    'structure': '🔗',
                    'mfe': '⚡',
                    'sequence': '🧬',
                    'location': '📍',
                    'interaction': '🤝',
                    'expression': '📊',
                    'general': '📖'
                }
                intent_icon = intent_colors.get(intent, '📖')
                
                st.info(f"{intent_icon} **Detected Intent:** {intent.title()}")
                
                # Main answer
                st.markdown(f"""
                <div style='background-color: #f0f9ff; padding: 1.5rem; border-radius: 0.5rem; border-left: 4px solid #667eea;'>
                    {result['answer']}
                </div>
                """, unsafe_allow_html=True)
                
                # Confidence metrics
                st.markdown("### 📈 Confidence Metrics")
                conf = result['confidence']
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    confidence_pct = conf['overall_confidence']
                    color = "🟢" if confidence_pct >= 0.8 else "🟡" if confidence_pct >= 0.6 else "🔴"
                    st.metric(
                        "Overall Confidence",
                        f"{color} {confidence_pct:.1%}",
                        help="Average confidence across all data sources"
                    )
                
                with col2:
                    st.metric(
                        "High-Confidence Data",
                        f"{conf['high_confidence_count']}/{conf['total_edges']}",
                        help="Data points with confidence ≥ 85%"
                    )
                
                with col3:
                    st.metric(
                        "Total Data Points",
                        conf['total_edges'],
                        help="Total interactions/data found"
                    )
            
            # TAB 2: KNOWLEDGE GRAPH
            with tab2:
                st.markdown("### 🕸️ Interactive Knowledge Graph")
                
                graph = result['graph']
                
                if graph and graph.number_of_nodes() > 0:
                    # Graph visualization
                    fig, ax = plt.subplots(figsize=(14, 10))
                    
                    pos = nx.spring_layout(graph, k=2.5, iterations=50, seed=42)
                    
                    # Node styling
                    node_colors = []
                    node_sizes = []
                    for node, data in graph.nodes(data=True):
                        node_type = data.get('type', 'unknown')
                        if node_type == 'lncRNA':
                            node_colors.append('#FF6B6B')
                            node_sizes.append(3500)
                        elif node_type == 'protein':
                            node_colors.append('#4ECDC4')
                            node_sizes.append(2500)
                        elif node_type in ['miRNA', 'mirna']:
                            node_colors.append('#95E1D3')
                            node_sizes.append(2500)
                        else:
                            node_colors.append('#95A5A6')
                            node_sizes.append(2000)
                    
                    # Draw nodes
                    nx.draw_networkx_nodes(
                        graph, pos,
                        node_color=node_colors,
                        node_size=node_sizes,
                        alpha=0.9,
                        linewidths=2,
                        edgecolors='white'
                    )
                    
                    # Draw edges with confidence coloring
                    for u, v, data in graph.edges(data=True):
                        confidence = data.get('confidence', 0.5)
                        if confidence >= 0.9:
                            color, width = '#2ECC71', 3.5
                        elif confidence >= 0.8:
                            color, width = '#F39C12', 2.5
                        elif confidence >= 0.6:
                            color, width = '#3498DB', 2.0
                        else:
                            color, width = '#95A5A6', 1.5
                        
                        nx.draw_networkx_edges(
                            graph, pos, [(u, v)],
                            edge_color=color,
                            width=width,
                            alpha=0.7,
                            arrows=True,
                            arrowsize=25
                        )
                    
                    # Labels
                    labels = {n: d.get('name', n.split(':')[1] if ':' in n else n) 
                             for n, d in graph.nodes(data=True)}
                    nx.draw_networkx_labels(graph, pos, labels, 
                                           font_size=11, font_weight='bold')
                    
                    # Legend
                    legend_elements = [
                        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF6B6B', 
                                  markersize=15, label='lncRNA', markeredgecolor='white', markeredgewidth=2),
                        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4ECDC4', 
                                  markersize=12, label='Protein', markeredgecolor='white', markeredgewidth=2),
                        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#95E1D3', 
                                  markersize=12, label='miRNA', markeredgecolor='white', markeredgewidth=2),
                        plt.Line2D([0], [0], color='#2ECC71', linewidth=3, label='High conf. (≥90%)'),
                        plt.Line2D([0], [0], color='#F39C12', linewidth=2.5, label='Good conf. (≥80%)'),
                        plt.Line2D([0], [0], color='#95A5A6', linewidth=1.5, label='Lower conf.')
                    ]
                    
                    plt.legend(handles=legend_elements, loc='upper left', fontsize=10,
                              framealpha=0.9, edgecolor='gray')
                    
                    plt.title(f"Knowledge Graph: {result['results'].get('entity_name', 'Query')}", 
                             fontsize=16, fontweight='bold', pad=20)
                    plt.axis('off')
                    plt.tight_layout()
                    
                    st.pyplot(fig)
                    plt.close()
                    
                    # Graph statistics
                    st.markdown("### 📊 Graph Statistics")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Nodes", graph.number_of_nodes())
                    with col2:
                        st.metric("Total Edges", graph.number_of_edges())
                    with col3:
                        lncrna_nodes = sum(1 for n, d in graph.nodes(data=True) if d.get('type') == 'lncRNA')
                        st.metric("lncRNA Nodes", lncrna_nodes)
                    with col4:
                        protein_nodes = sum(1 for n, d in graph.nodes(data=True) if d.get('type') == 'protein')
                        mirna_nodes = sum(1 for n, d in graph.nodes(data=True) if d.get('type') in ['miRNA', 'mirna'])
                        st.metric("Partners", protein_nodes + mirna_nodes)
                else:
                    st.info("📊 No graph data available for this query type")
            
            # TAB 3: DETAILED ANALYSIS
            with tab3:
                st.markdown("### 🔬 Detailed Analysis")
                
                results_data = result['results']
                
                # Sequence Information
                if 'sequence' in results_data and 'error' not in results_data['sequence']:
                    with st.expander("🧬 **Sequence Analysis**", expanded=True):
                        seq = results_data['sequence']
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Length", f"{seq.get('length', 0):,} nt")
                        with col2:
                            st.metric("GC Content", f"{seq.get('gc_content', 0)}%")
                        with col3:
                            st.metric("Coding Potential", seq.get('coding_potential', 'N/A'))
                        
                        if seq.get('sequence'):
                            st.markdown("**Sequence Preview:**")
                            full_seq = seq['sequence']
                            st.code(f"5' - {full_seq[:100]}... (showing first 100 nt) - 3'", language="")
                            
                            if st.button("📋 Copy Full Sequence"):
                                st.code(full_seq, language="")
                
                # Structure Information
                if 'structure' in results_data and 'error' not in results_data['structure']:
                    with st.expander("🔗 **Secondary Structure**", expanded=True):
                        struct = results_data['structure']
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("MFE", f"{struct.get('mfe', 0):.2f} kcal/mol",
                                     help="Minimum Free Energy - more negative = more stable")
                            st.metric("MFE per nt", f"{struct.get('mfe_per_nt', 0):.4f} kcal/mol/nt")
                        
                        with col2:
                            analysis = struct.get('analysis', {})
                            st.metric("Base Pairs", analysis.get('base_pairs', 0))
                            st.metric("Stability", analysis.get('stability', 'N/A'))
                        
                        st.markdown("**Dot-Bracket Notation:**")
                        st.code(struct.get('dot_bracket', 'N/A'), language="")
                        
                        if results_data.get('structure_region'):
                            st.info(f"📌 Structure predicted for: {results_data['structure_region']}")
                
                # Interaction Information
                if 'interactions' in results_data and 'error' not in results_data['interactions']:
                    with st.expander("🤝 **Molecular Interactions**", expanded=True):
                        interactions = results_data['interactions']
                        
                        # Proteins
                        proteins = interactions.get('protein_interactions', [])
                        if proteins:
                            st.markdown(f"**Protein Partners ({len(proteins)}):**")
                            for i, p in enumerate(proteins[:10], 1):
                                conf_color = "🟢" if p['confidence'] >= 0.85 else "🟡" if p['confidence'] >= 0.7 else "🔴"
                                st.text(f"{i}. {p['partner']} - {p['method']} {conf_color} ({p['confidence']:.0%})")
                            
                            if len(proteins) > 10:
                                st.caption(f"... and {len(proteins) - 10} more")
                        
                        # miRNAs
                        mirnas = interactions.get('mirna_interactions', [])
                        if mirnas:
                            st.markdown(f"**miRNA Partners ({len(mirnas)}):**")
                            for i, m in enumerate(mirnas[:10], 1):
                                conf_color = "🟢" if m['confidence'] >= 0.85 else "🟡" if m['confidence'] >= 0.7 else "🔴"
                                st.text(f"{i}. {m['partner']} - {m['method']} {conf_color} ({m['confidence']:.0%})")
                            
                            if len(mirnas) > 10:
                                st.caption(f"... and {len(mirnas) - 10} more")
                
                # Expression/Location
                if 'expression' in results_data and 'error' not in results_data['expression']:
                    with st.expander("📍 **Genomic Location & Expression**", expanded=True):
                        expr = results_data['expression']
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**Chromosome:** {expr.get('chromosome', 'N/A')}")
                            st.markdown(f"**Location:** {expr.get('location_string', 'N/A')}")
                        with col2:
                            st.markdown(f"**Strand:** {expr.get('strand', 'N/A')}")
                            if expr.get('genomic_span'):
                                st.markdown(f"**Genomic Span:** {expr['genomic_span']:,} bp")
            
            # TAB 4: RAW DATA
            with tab4:
                st.markdown("### 📊 Raw Data (JSON)")
                
                st.json({
                    'query': result['query'],
                    'detected_intent': result.get('intent'),
                    'confidence': result['confidence'],
                    'entity_info': {
                        'name': results_data.get('entity_name'),
                        'type': results_data.get('entity_type'),
                        'id': results_data.get('entity_id')
                    },
                    'data_sources': list(results_data.keys())
                })
                
                with st.expander("🔍 Full Results Object"):
                    st.json(results_data)
            
            # TAB 5: QUERY INFO
            with tab5:
                st.markdown("### ℹ️ Query Analysis Details")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Query Understanding:**")
                    st.write(f"• **Type:** {results_data.get('query_type', 'N/A')}")
                    st.write(f"• **Entity:** {results_data.get('entity_name', 'N/A')}")
                    st.write(f"• **Entity Type:** {results_data.get('entity_type', 'N/A')}")
                    st.write(f"• **Intent:** {results_data.get('specific_intent', 'N/A')}")
                
                with col2:
                    st.markdown("**System Information:**")
                    st.write(f"• **Entity ID:** {results_data.get('entity_id', 'Not found')}")
                    st.write(f"• **Data Source:** {results_data.get('sequence', {}).get('source', 'N/A')}")
                    
                    agents_used = []
                    if 'sequence' in results_data: agents_used.append('Sequence')
                    if 'structure' in results_data: agents_used.append('Structure')
                    if 'interactions' in results_data: agents_used.append('Interaction')
                    if 'expression' in results_data: agents_used.append('Expression')
                    
                    st.write(f"• **Agents Used:** {', '.join(agents_used) if agents_used else 'None'}")
                
                # Confidence breakdown
                if result['confidence']['total_edges'] > 0:
                    st.markdown("---")
                    st.markdown("**Confidence Distribution:**")
                    
                    conf = result['confidence']
                    total = conf['total_edges']
                    high = conf['high_confidence_count']
                    medium = total - high
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.progress(high / total if total > 0 else 0)
                        st.caption(f"High confidence: {high}/{total} ({high/total*100:.1f}%)")
                    with col2:
                        st.progress(medium / total if total > 0 else 0)
                        st.caption(f"Medium/Low confidence: {medium}/{total} ({medium/total*100:.1f}%)")
        
        except Exception as e:
            st.error(f"❌ **Error processing query:** {str(e)}")
            
            with st.expander("🐛 Debug Information"):
                st.exception(e)
                st.write("**Query:**", query)
                st.write("**System Status:**", "Initialized" if system else "Not initialized")

# Quick examples at bottom
st.markdown("---")
st.markdown("### 💡 Quick Start Examples")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🔗 Structure Queries**")
    st.code("What is the secondary structure of MALAT1?")
    st.code("Show me the MFE of miR-21")

with col2:
    st.markdown("**🤝 Interaction Queries**")
    st.code("What proteins does NEAT1 interact with?")
    st.code("Which lncRNAs interact with miR-21?")

with col3:
    st.markdown("**📍 Location Queries**")
    st.code("Where is XIST located?")
    st.code("Give me the sequence of H19")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 2rem 0; color: #666;'>
    <p style='font-size: 0.9rem; margin-bottom: 0.5rem;'>
        <strong>🧬 Enhanced lncRNA Functional Annotation System v2.0</strong>
    </p>
    <p style='font-size: 0.8rem;'>
        Powered by: <strong>GENCODE v46</strong> • <strong>miRBase</strong> • <strong>NPInter</strong> • 
        <strong>Ensembl</strong> • <strong>ViennaRNA</strong> • <strong>Groq AI</strong>
    </p>
    <p style='font-size: 0.75rem; color: #999; margin-top: 0.5rem;'>
        Multi-Agent Architecture with Intent Detection & Structure Prediction
    </p>
</div>
""", unsafe_allow_html=True)