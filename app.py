import streamlit as st
import sys
sys.path.append('./src')

from complete_system import CompleteLncRNASystem
import networkx as nx
import matplotlib.pyplot as plt

st.set_page_config(page_title="lncRNA Functional Annotation", layout="wide")

@st.cache_resource
def init_system():
    return CompleteLncRNASystem(groq_api_key=st.secrets["GROQ_API_KEY"])

st.title("🧬 lncRNA Functional Annotation System")
st.markdown("### Multi-Agent Knowledge Graph System with Natural Language Interface")

st.sidebar.header("📋 About")
st.sidebar.info("""
**This system uses:**
- 🤖 4 specialized data agents
- 🕸️ Knowledge graph construction  
- 🧠 LLM-powered query understanding
- 💬 Natural language generation

**Available lncRNAs:**
MALAT1, NEAT1, XIST, H19, HOTAIR, MEG3
""")
st.sidebar.markdown("---")
st.sidebar.markdown("**System Status:** 🟢 Online")

query = st.text_input("🔍 Ask a question about lncRNAs:", 
                     placeholder="e.g., What proteins does MALAT1 interact with?",
                     help="Enter any question about lncRNA functions, interactions, or locations")

if st.button("🚀 Analyze", type="primary", use_container_width=True):
    if query:
        with st.spinner("🔄 Processing your query..."):
            try:
                system = init_system()
                result = system.process_query(query)
                
                # Answer section
                st.markdown("## 💬 Answer")
                st.success(result['answer'])
                
                # Graph visualization
                st.markdown("## 📊 Knowledge Graph")
                fig, ax = plt.subplots(figsize=(12, 8))
                
                graph = result['graph']
                pos = nx.spring_layout(graph, k=2, iterations=50)
                
                node_colors = []
                node_sizes = []
                for node, data in graph.nodes(data=True):
                    if data.get('type') == 'lncRNA':
                        node_colors.append('#FF6B6B')
                        node_sizes.append(3000)
                    elif data.get('type') == 'protein':
                        node_colors.append('#4ECDC4')
                        node_sizes.append(2000)
                    else:
                        node_colors.append('#95E1D3')
                        node_sizes.append(2000)
                
                nx.draw(graph, pos, node_color=node_colors, node_size=node_sizes,
                       with_labels=True, 
                       labels={n: d.get('name', n) for n, d in graph.nodes(data=True)},
                       font_size=10, font_weight='bold', arrows=True, 
                       arrowsize=20, edge_color='gray', width=2, alpha=0.7, ax=ax)
                
                ax.set_title("Interaction Network", fontsize=14, fontweight='bold')
                st.pyplot(fig)
                
                # Confidence metrics
                st.markdown("## 📈 Confidence Analysis")
                col1, col2, col3 = st.columns(3)
                
                conf = result['confidence']
                col1.metric("Overall Confidence", 
                           f"{conf['overall_confidence']:.1%}",
                           help="Average confidence across all interactions")
                col2.metric("High Confidence Interactions", 
                           f"{conf['high_confidence_count']}/{conf['total_edges']}",
                           help="Interactions with confidence ≥ 0.85")
                col3.metric("Total Interactions", 
                           conf['total_edges'],
                           help="Total edges in knowledge graph")
                
                # Additional details in expander
                with st.expander("📋 View Detailed Results"):
                    st.json({
                        'query': result['query'],
                        'lncrna': result['results']['lncrna_name'],
                        'agents_called': result['results'].get('intent', 'N/A'),
                        'graph_stats': {
                            'nodes': graph.number_of_nodes(),
                            'edges': graph.number_of_edges()
                        }
                    })
                    
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Please try a different query or check the logs.")
    else:
        st.warning("⚠️ Please enter a query")

# Example queries
st.markdown("---")
st.markdown("### 💡 Example Queries")
col1, col2 = st.columns(2)

with col1:
    st.info("**Interaction queries:**\n• What proteins does MALAT1 interact with?\n• Is NEAT1 involved with miR-101?")
    
with col2:
    st.info("**Location queries:**\n• Where is XIST located?\n• Tell me about HOTAIR")

# Footer
st.markdown("---")
st.caption("🧬 lncRNA Functional Annotation System | Powered by Multi-Agent AI")
