# Build the complete Customer Support Intelligence application
import streamlit as st
import pandas as pd
import joblib
import os
import re
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

# Configure the application
st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="CS",
    layout="wide"
)

# Locate project folders
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_folder = os.path.join(project_folder, "output")

# Load machine learning models and vectorizers
ticket_model = joblib.load(os.path.join(output_folder, "ticket_type_model.pkl"))
ticket_vectorizer = joblib.load(os.path.join(output_folder, "tfidf_vectorizer.pkl"))

sentiment_model = joblib.load(os.path.join(output_folder, "sentiment_model.pkl"))
sentiment_vectorizer = joblib.load(os.path.join(output_folder, "sentiment_vectorizer.pkl"))

priority_model = joblib.load(os.path.join(output_folder, "priority_model.pkl"))
priority_vectorizer = joblib.load(os.path.join(output_folder, "priority_vectorizer.pkl"))

routing_model = joblib.load(os.path.join(output_folder, "routing_model.pkl"))
routing_vectorizer = joblib.load(os.path.join(output_folder, "routing_vectorizer.pkl"))

# Load anonymized support tickets
data_path = os.path.join(output_folder, "anonymized_support_tickets.csv")
df = pd.read_csv(data_path)

# Prepare text for machine learning predictions
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Load knowledge base and find the most relevant article
def search_knowledge_base(query):

    kb_path = os.path.join(output_folder, "support_knowledge_base.csv")
    vectorizer_path = os.path.join(output_folder, "kb_vectorizer.pkl")
    vectors_path = os.path.join(output_folder, "kb_vectors.pkl")

    kb_df = pd.read_csv(kb_path)
    kb_vectorizer = joblib.load(vectorizer_path)
    kb_vectors = joblib.load(vectors_path)

    query_vector = kb_vectorizer.transform([clean_text(query)])
    similarities = cosine_similarity(query_vector, kb_vectors)[0]

    best_index = similarities.argmax()

    if similarities[best_index] < 0.2:
        return None, None, similarities[best_index]

    article = kb_df.iloc[best_index]

    return article, best_index, similarities[best_index]


# Application heading
st.title("Customer Support Intelligence System")

st.write(
    "An intelligent platform for ticket classification, sentiment analysis, "
    "priority detection and support response assistance."
)

# Navigation
st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select a Page",
    [
        "Dashboard",
        "Ticket Queue",
        "Ticket Analysis",
        "Knowledge Base",
        "Response Approval"
    ]
)


# PAGE 1: DASHBOARD
if page == "Dashboard":

    st.subheader("Support Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Tickets", len(df))

    with col2:
        st.metric(
            "Critical Tickets",
            len(df[df["priority"] == "critical"])
        )

    with col3:
        st.metric(
            "High Priority Tickets",
            len(df[df["priority"] == "high"])
        )

    with col4:
        st.metric(
            "Negative Sentiment",
            len(df[df["sentiment"].isin(["angry", "frustrated"])])
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ticket Priority Distribution")
        st.bar_chart(df["priority"].value_counts())

    with col2:
        st.subheader("Customer Sentiment Distribution")
        st.bar_chart(df["sentiment"].value_counts())

    st.subheader("Most Common Support Topics")
    st.bar_chart(df["topic"].value_counts())

    st.subheader("Ticket Routing Distribution")
    st.bar_chart(df["routing"].value_counts())


# PAGE 2: TICKET QUEUE
elif page == "Ticket Queue":

    st.subheader("Customer Support Ticket Queue")

    search_text = st.text_input("Search tickets")

    col1, col2 = st.columns(2)

    with col1:
        priority_filter = st.selectbox(
            "Filter by Priority",
            ["All", "critical", "high", "medium", "low"]
        )

    with col2:
        topic_options = ["All"] + sorted(df["topic"].dropna().unique().tolist())

        topic_filter = st.selectbox(
            "Filter by Topic",
            topic_options
        )

    filtered_df = df.copy()

    if search_text:
        search_columns = ["body_anonymized", "subject"]
        search_columns = [
            col for col in search_columns if col in filtered_df.columns
        ]

        search_condition = pd.Series(False, index=filtered_df.index)

        for col in search_columns:
            search_condition = search_condition | filtered_df[col].astype(str).str.contains(
                search_text, case=False, na=False
            )

        filtered_df = filtered_df[search_condition]

    if priority_filter != "All":
        filtered_df = filtered_df[
            filtered_df["priority"] == priority_filter
        ]

    if topic_filter != "All":
        filtered_df = filtered_df[
            filtered_df["topic"] == topic_filter
        ]

    st.write("Matching Tickets:", len(filtered_df))

    display_columns = [
        col for col in [
            "ticket_id", "created_at", "subject", "topic",
            "type", "priority", "sentiment", "routing"
        ] if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True
    )

    if len(filtered_df) > 0:
        selected_ticket = st.selectbox(
            "Select a Ticket ID to view details",
            filtered_df["ticket_id"].astype(str).tolist()
        )

        ticket_details = filtered_df[
            filtered_df["ticket_id"].astype(str) == selected_ticket
        ].iloc[0]

        st.subheader("Ticket Details")

        st.write("Ticket ID:", selected_ticket)
        st.write("Subject:", ticket_details.get("subject", ""))
        st.write("Message:", ticket_details.get("body_anonymized", ""))


# PAGE 3: TICKET ANALYSIS
elif page == "Ticket Analysis":

    st.subheader("AI-Based Ticket Analysis")

    user_message = st.text_area(
        "Enter the customer support message",
        placeholder="Example: My payment was deducted but my account is not activated."
    )

    if st.button("Analyze Ticket"):

        if user_message.strip():

            processed_text = clean_text(user_message)

            ticket_input = ticket_vectorizer.transform([processed_text])
            sentiment_input = sentiment_vectorizer.transform([processed_text])
            priority_input = priority_vectorizer.transform([processed_text])
            routing_input = routing_vectorizer.transform([processed_text])

            predicted_type = ticket_model.predict(ticket_input)[0]
            predicted_sentiment = sentiment_model.predict(sentiment_input)[0]
            predicted_priority = priority_model.predict(priority_input)[0]
            predicted_routing = routing_model.predict(routing_input)[0]

            st.success("Ticket analysis completed")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Ticket Type", predicted_type)
                st.metric("Customer Sentiment", predicted_sentiment)

            with col2:
                st.metric("Predicted Priority", predicted_priority)
                st.metric("Suggested Routing", predicted_routing)

            st.warning(
                "These are machine learning predictions. "
                "A support agent should verify them before taking action."
            )

        else:
            st.warning("Please enter a customer message.")


# PAGE 4: KNOWLEDGE BASE
elif page == "Knowledge Base":

    st.subheader("Support Knowledge Base")

    st.write(
        "Search support documentation to find relevant articles "
        "for customer problems."
    )

    knowledge_query = st.text_area(
        "Enter a customer problem",
        placeholder="Example: My dashboard is showing incorrect data."
    )

    if st.button("Search Knowledge Base"):

        if knowledge_query.strip():

            try:
                article, index, score = search_knowledge_base(knowledge_query)

                if article is not None:

                    title = article.get("title", "Support Article")
                    content = article.get("content", "")

                    st.success("Relevant support article found")

                    st.subheader(title)
                    st.write(content)

                    st.metric(
                        "Article Similarity",
                        f"{score:.2%}"
                    )

                    st.session_state["selected_article"] = title
                    st.session_state["selected_content"] = content
                    st.session_state["knowledge_query"] = knowledge_query

                else:
                    st.warning(
                        "No sufficiently relevant article was found. "
                        "Please refer the ticket to a support agent."
                    )

            except Exception as e:
                st.error("Knowledge Base Error: " + str(e))

        else:
            st.warning("Please enter a customer problem.")


# PAGE 5: RESPONSE APPROVAL
elif page == "Response Approval":

    st.subheader("Human Response Approval")

    st.write(
        "Find a relevant support article and prepare a draft response. "
        "A human agent must review the response before it is used."
    )

    customer_message = st.text_area(
        "Customer Message",
        placeholder="Enter the customer's issue here."
    )

    if st.button("Generate Draft Response"):

        if customer_message.strip():

            try:
                article, index, score = search_knowledge_base(customer_message)

                if article is not None:

                    article_title = article.get("title", "Support Article")
                    article_content = article.get("content", "")

                    draft = (
                        "Hello,\n\n"
                        "Thank you for contacting our support team.\n\n"
                        "Based on our support guide for "
                        + article_title + ":\n\n"
                        + str(article_content)[:700]
                        + "\n\nPlease let us know if you need further assistance.\n\n"
                        "Regards,\nCustomer Support Team"
                    )

                    st.session_state["draft_response"] = draft
                    st.session_state["draft_article"] = article_title
                    st.session_state["draft_customer_message"] = customer_message
                    st.session_state["draft_similarity"] = score

                else:
                    st.warning(
                        "No relevant support article found. "
                        "A draft response cannot be prepared."
                    )

            except Exception as e:
                st.error("Response generation error: " + str(e))

        else:
            st.warning("Please enter a customer message.")

    if "draft_response" in st.session_state:

        st.subheader("Suggested Draft Response")

        st.write("Related Article:", st.session_state["draft_article"])

        st.text_area(
            "Review and edit the response",
            value=st.session_state["draft_response"],
            height=200,
            key="edited_draft"
        )

        st.warning(
            "This is a demonstration response based on sample knowledge "
            "base content. Verify it before sending to a customer."
        )

        decision = st.radio(
            "Agent Decision",
            ["Pending", "Approved", "Rejected"]
        )

        if st.button("Save Approval Decision"):

            if decision == "Pending":
                st.warning("Please select Approved or Rejected.")

            else:

                log_entry = {
                    "customer_message": st.session_state["draft_customer_message"],
                    "article": st.session_state["draft_article"],
                    "draft_response": st.session_state["edited_draft"],
                    "decision": decision,
                    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }

                log_path = os.path.join(
                    output_folder,
                    "response_approval_log.csv"
                )

                new_log = pd.DataFrame([log_entry])

                if os.path.exists(log_path):
                    old_log = pd.read_csv(log_path)
                    new_log = pd.concat(
                        [old_log, new_log],
                        ignore_index=True
                    )

                new_log.to_csv(log_path, index=False)

                st.success("Approval decision saved successfully.")

                del st.session_state["draft_response"]
                del st.session_state["draft_article"]
                del st.session_state["draft_customer_message"]
                del st.session_state["draft_similarity"]
