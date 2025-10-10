🔮 AI-Powered Stock Forecasting and Analysis App

This project is a college-level AI-based web application that forecasts stock prices and provides detailed insights using Machine Learning and Gemini AI.
It is built with Python and Streamlit, fetching live stock market data from Yahoo Finance and Finnhub APIs.

🎯 Project Objective

The aim of this project is to create an interactive and intelligent system that:

Predicts stock prices using ML models.

Analyzes technical indicators (RSI, Moving Averages, etc.).

Allows users to ask financial questions through an AI assistant powered by Google Gemini.

Provides easy-to-understand charts and metrics in a user-friendly dashboard.

⚙️ Features

✅ Real-time stock data fetching (via Yahoo Finance & Finnhub APIs)

✅ Predictive modeling using Linear Regression, Random Forest, and Decision Tree

✅ RSI and Moving Average (MA20 & MA50) analysis

✅ Interactive dashboard with price forecasts and metrics

✅ AI chatbot integration for financial Q&A (Gemini API)

✅ Support for global and Indian market tickers (NSE, NASDAQ, etc.)

🧠 Tech Stack
Category	Tools / Libraries Used
Language	Python
Framework	Streamlit
APIs	Yahoo Finance, Finnhub
Machine Learning	scikit-learn
Visualization	Matplotlib, Pandas
AI Assistant	Google Gemini API
Editor	Visual Studio Code
Version Control	Git & GitHub
🧩 Project Structure

📂 StockForecasting/
┣ 📂 pages/ → Streamlit multipage setup
┣ 📂 presentation/ → PPT and project documentation
┣ 📄 Home.py → Main entry point (Streamlit app)
┣ 📄 utils.py → Core functions (data fetching, ML, AI)
┣ 📄 requirements.txt → Dependencies list
┣ 📄 LICENSE → MIT License
┗ 📄 README.md → Project documentation

🚀 How to Run the Project

Clone the repository

git clone https://github.com/Kanishka-2004/StockForecasting.git
cd StockForecasting


Install the required dependencies

pip install -r requirements.txt


Run the Streamlit app

streamlit run Home.py


Open in browser

http://localhost:8501

📊 Example Queries

“Predict the next 30 days of MSFT stock.”

“Compare TATA Power and Microsoft performance.”

“Explain RSI and price movement for Reliance.”

The AI assistant fetches live data, interprets it, and generates clear explanations with technical indicators.

📈 Models Used
Model	Accuracy (R²)	MAE	Description
Linear Regression	85–90%	Low	Good for smooth trends
Random Forest	70–85%	Moderate	Captures non-linear patterns
Decision Tree	60–80%	Moderate	Works for basic trend patterns
🎓 Learning Outcomes

Learned about financial data analysis and ML model tuning.

Understood RSI, MA indicators, and their significance in market prediction.

Integrated AI APIs (Gemini) for natural language interaction.

Deployed a fully functional Streamlit web app with dynamic charts.

🧑‍💻 Author
Kanishka
Student Developer | AI & Data Enthusiast
📧 kanishkasnow22@gmail.com

Kanishka
Student Developer | AI & Data Enthusiast
📧 kanishka2004@example.com
