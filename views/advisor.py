"""Module B: agricultural advisor (propositional-logic inference over the knowledge base)."""
import streamlit as st
from utils.ui import hero, note, section, load_or_stop
from integration import district_context, env_facts


def render():
    data, rb = load_or_stop()
    hero("Agricultural Advisory System",
         "Ask in your own words. Answers come only from the verified knowledge base through propositional-logic rules: no external AI, no invented doses.", "🩺")
    section("⚡", "Try an example (one click)")
    examples = [("🌾 Rust in wheat", dict(question="How can I prevent rust in wheat?")),
                ("🍅 Rotten bottoms", dict(question="my tomatoes have rotten bottoms")),
                ("🌽 Worms in maize", dict(question="worms eating my maize leaves")),
                ("🍚 Rice practices", dict(question="What are the relevant agricultural practices for rice?")),
                ("❓ Leaves are yellow", dict(question="leaves are yellow")),
                ("💊 DAP dose?", dict(question="How much DAP per acre for wheat?"))]
    for i, (col, (label, ex)) in enumerate(zip(st.columns(3), examples[:3])):
        if col.button(label, key=f"adv_ex{i}", use_container_width=True):
            st.session_state.update(adv_question=ex.get("question", ""), adv_crop="Any", adv_cats=[], adv_stage="Any", adv_district="Any", adv_symptoms="", adv_auto=True)
    for i, (col, (label, ex)) in enumerate(zip(st.columns(3), examples[3:]), start=3):
        if col.button(label, key=f"adv_ex{i}", use_container_width=True):
            st.session_state.update(adv_question=ex.get("question", ""), adv_crop="Any", adv_cats=[], adv_stage="Any", adv_district="Any", adv_symptoms="", adv_auto=True)
    section("🔎", "Or ask your own question")
    with st.form("advisor_form"):
        question = st.text_input("Your question (everyday words are fine)", key="adv_question", placeholder="e.g. Why are my wheat leaves turning yellow?")
        c = st.columns(4)
        crop = c[0].selectbox("Crop (optional)", ["Any"] + sorted(rb.kb_crops), key="adv_crop")
        cats = c[1].multiselect("Category (optional)", rb.categories, key="adv_cats")
        stage = c[2].selectbox("Growth stage (optional)", ["Any"] + rb.stage_options, key="adv_stage")
        district = c[3].selectbox("District (optional)", ["Any"] + data["districts"], key="adv_district")
        symptoms = st.text_input("Extra symptoms or conditions (optional)", key="adv_symptoms", placeholder="e.g. orange powder on leaves, stunted plants")
        submitted = st.form_submit_button("🩺 Get advice", type="primary")
    go = submitted or st.session_state.pop("adv_auto", False)
    if not go:
        note("Tip: you can ask about causes, symptoms, prevention, treatment or general practices. Naming the crop gives better answers. "
             "Prices, weather and finance are outside the knowledge base, and per-acre doses are not available in it.")
        return
    dist = None if district == "Any" else district
    env = {}
    if dist:
        ctx = district_context(data, dist, 2000, 2024)
        if ctx:
            env = env_facts(ctx)
            with st.expander(f"Environmental context for {dist} (soil/climate file)"):
                m = st.columns(4)
                m[0].metric("Soil type", ctx["soil_type"]); m[1].metric("Soil pH", f"{ctx['soil_ph']:.2f}")
                m[2].metric("Water availability", ctx["water"]); m[3].metric("Mean rainfall (mm)", f"{ctx['rainfall_mm']:.0f}")
                for n in ctx.get("notes", []):
                    st.caption("• " + n)
    a = rb.answer(question=question, crop=None if crop == "Any" else crop, categories=cats, stage=None if stage == "Any" else stage,
                  symptoms=symptoms, district=dist, env=env)
    P = a["parsed"]
    st.markdown(f"**Understood:** intent = {', '.join(a['intents']) or 'not clear'} · crop = {', '.join(P['crops']) or 'not stated'} · "
                f"terms = {', '.join(P['symptom_words']) or '-'}" + (f" · also matched as: {', '.join(P['expanded_terms'])}" if P["expanded_terms"] else ""))
    if not a["supported"]:
        st.warning(a["message"])
    else:
        (st.success if a["confidence"] == "Strong" else st.info)(a["message"])
        if a["direct_answer"]:
            st.markdown(f"#### Answer\n{a['direct_answer']}")
        for m in a["matches"]:
            with st.expander(f"{m['crop']} · {m['category']} · {m['cause']}   ({m['mode']}, score {m['score']})", expanded=m is a["matches"][0]):
                st.markdown(f"**Observed symptoms in KB:** {m['symptoms']}")
                st.markdown(f"**Possible cause:** {m['cause']}")
                if m["conditions"]:
                    st.markdown(f"**Relevant conditions:** {m['conditions']}")
                st.markdown(f"**Recommended action:** {m['action']}")
                st.markdown(f"**Prevention:** {m['prevention']}")
                st.markdown(f"**Growth stage:** {m['stage']} · **Applicable region:** {m['region']}")
                st.caption(f"Source: {m['source']} (KB entry {m['kb_id']})")
                if m["region_note"]:
                    st.info(m["region_note"])
                st.markdown(f"**Why this rule fired:** matched {', '.join(m['matched_words']) or 'category/crop context'}")
                st.code("\n".join(m["trace"][:14]), language="text")
    for lim in a["limitations"]:
        st.warning(lim)
    if a["follow_ups"]:
        st.markdown("**To help me answer better:**")
        for f in a["follow_ups"]:
            st.markdown(f"- {f}")
    for n in a["env_notes"]:
        st.info(f"Environmental rule fired: {n['rule']} → {n['cause']}: {n['action']} (Source: {n['source']})")
    with st.expander("What the advisor knew and did not know"):
        st.write({k: v for k, v in a["context_used"].items() if v})
        st.write("Not provided: " + (", ".join(a["context_missing"]) or "nothing"))
        st.code(", ".join(a["facts"][:60]) + (" ..." if len(a["facts"]) > 60 else ""), language="text")
        st.caption(f"{a['n_rules']:,} Horn clauses compiled from {len(rb.kb)} knowledge-base entries (all fields: symptoms, causes, conditions, actions, prevention, stage); inference = forward chaining.")
    note("Guidance is limited to what the knowledge base states. A symptom match is a possible explanation, not a confirmed diagnosis; consult a local agriculture extension officer.")
