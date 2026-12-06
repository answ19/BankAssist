"""Customer-facing BankAssist screen (Streamlit).

    streamlit run customer_app.py

A customer types a question. BankAssist classifies it and either answers from an
approved FAQ or sends it to staff. A customer whose question went to staff can come
back with the request number to see the reviewer's final answer. Staff review
requests in the other screen:  streamlit run review_app.py  (same database).

Set BANKASSIST_DB_PATH to use a database other than bankassist.db.
"""

import os

import streamlit as st

import classifier
import database
import pipeline
import routing

DB_PATH = os.environ.get("BANKASSIST_DB_PATH", str(database.DB_PATH))
REJECTED_DEFAULT = ("Staff could not answer this question here. "
                    "Please contact support through the app.")

st.set_page_config(page_title="BankAssist", layout="centered")
st.title("BankAssist")
st.caption("Course demo. FAQ answers are demo content, not real bank policy. "
           "BankAssist cannot see your accounts or make transactions. "
           "Never type card numbers, PINs or passwords.")
database.initialize_database(DB_PATH)


@st.cache_resource
def get_model():
    return classifier.load_model()


try:
    model = get_model()
except ValueError as error:
    st.error(str(error))
    st.stop()

ask_tab, status_tab = st.tabs(["Ask a question", "Check my request"])

with ask_tab:
    with st.form("ask"):
        query = st.text_area("How can we help?", placeholder="For example: I want to activate my card")
        use_ollama = st.checkbox("Let the local Ollama model phrase approved answers (slower)",
                                 value=routing.USE_OLLAMA)
        asked = st.form_submit_button("Ask", type="primary")
    if asked:
        if not query.strip():
            st.warning("Please type a question first.")
        else:
            with st.spinner("Checking..."):
                result = pipeline.answer_query(query.strip(), model, db_path=DB_PATH,
                                               use_ollama=use_ollama)
            st.session_state["last_request_id"] = result["request_id"]
            if result["status"] == "answered":
                st.success(result["system_response"])
                st.caption("Answered automatically. Request number {}.".format(result["request_id"]))
            else:
                st.warning("Your question has been sent to a member of staff for review. "
                           "Your request number is **{}**. Open the 'Check my request' tab "
                           "later to see the answer.".format(result["request_id"]))
            with st.expander("How BankAssist decided"):
                st.write("Predicted intent: **{}** (confidence {:.2f}, automatic answers need at "
                         "least {:.2f})".format(result["predicted_intent"], result["confidence_score"],
                                                routing.CONFIDENCE_THRESHOLD))
                st.write("Top guesses: " + ", ".join(
                    "{} {:.2f}".format(intent, score) for intent, score in result["top_intents"]))
                st.write("Status: {}".format(result["status"]))
                if result.get("review_reason"):
                    st.write("Why it went to staff: {}".format(result["review_reason"]))

with status_tab:
    request_id = st.number_input("Request number", min_value=1, step=1,
                                 value=int(st.session_state.get("last_request_id", 1)))
    if st.button("Check status"):
        request = database.get_request(int(request_id), DB_PATH)
        if request is None:
            st.error("No request with that number.")
        elif request["status"] == "answered":
            st.success(request["system_response"])
            st.caption("Answered automatically.")
        elif request["status"] == "pending_review":
            st.info("Still waiting for a member of staff. Please check again later.")
        elif request["status"] == "rejected":
            st.warning(request["final_response"] or REJECTED_DEFAULT)
            st.caption("Reviewed by staff.")
        else:
            st.success(request["final_response"])
            st.caption("Reviewed by staff ({}).".format(request["status"]))
