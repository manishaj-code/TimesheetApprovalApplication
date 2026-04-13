import streamlit as st

st.set_page_config(
    page_title="Zero-Touch Timesheet Approval",
    page_icon="⏱",
    layout="wide",
)

st.title("⏱ Zero-Touch Timesheet Approval")
st.markdown(
    """
<style>
div.stButton > button[kind="secondary"] {
    background-color: #16a34a !important;
    color: white !important;
    border: 1px solid #15803d !important;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #15803d !important;
    color: white !important;
    border: 1px solid #166534 !important;
}
</style>
""",
    unsafe_allow_html=True,
)
st.markdown("""
Welcome. Use the sidebar to navigate through each pipeline stage independently.

| Pipeline | Steps | Status |
|---|---|---|
| **Pipeline 1 — Upload / Extract / Normalize** | File upload → Pre-validation → Data extraction → Normalization | ✅ Ready |
| **Pipeline 2 — Comparison** | Field-level + day-wise comparison with truth document | ✅ Ready |
| **Pipeline 3 — Decision Engine** | Auto-approve / Manual review logic | ✅ Ready |
| **Pipeline 4 — Review** | Manual approve/reject queue with Approved/Rejected tabs | ✅ Ready |
""")
st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
btn_l, btn_r, _ = st.columns([0.50, 0.50, 4.76], gap="small")
with btn_l:
    if st.button("▶ Manually Run", type="primary"):
        st.session_state["reset_to_p1"] = True
        st.switch_page("pages/1_Pipeline_1_Upload_Extract_Normalize.py")
with btn_r:
    if st.button("⚡ AutoStart", type="secondary"):
        st.switch_page("pages/0_AutoStart_End_to_End.py")
