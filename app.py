import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("📈 Stock Price Prediction Dashboard")
st.markdown("**Predict stock prices using Linear Regression & KNN Classification**")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

# Popular ticker examples
popular_tickers = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Google": "GOOGL",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Meta (Facebook)": "META",
    "NVIDIA": "NVDA",
    "Berkshire Hathaway": "BRK.B",
    "JPMorgan Chase": "JPM",
    "Coca-Cola": "KO",
    "McDonald's": "MCD",
    "Nike": "NKE",
    "Intel": "INTC",
    "Cisco": "CSCO",
    "Adobe": "ADBE",
    "Netflix": "NFLX",
    "Spotify": "SPOT",
    "PayPal": "PYPL",
    "Square": "SQ",
    "Zoom": "ZM"
}

ticker_options = list(popular_tickers.keys())

# Stock ticker selection with selectbox
st.sidebar.write("**Select a Popular Ticker:**")
selected_ticker_name = st.sidebar.selectbox(
    "Choose from popular stocks:",
    ticker_options,
    index=0,
    label_visibility="collapsed"
)
ticker = popular_tickers[selected_ticker_name]

# Or enter custom ticker
st.sidebar.write("**Or Enter Custom Ticker:**")
custom_ticker = st.sidebar.text_input("Enter Stock Ticker (e.g., AMD, BA, GE)", value="", max_chars=5, placeholder="e.g., AAPL").upper()
if custom_ticker:
    ticker = custom_ticker

# Date range selection
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.sidebar.date_input("Start Date", value=datetime(2024, 1, 1))
with col2:
    end_date = st.sidebar.date_input("End Date", value=datetime(2025, 12, 9))

# Data loading spinner
with st.spinner(f"📊 Downloading {ticker} data..."):
    try:
        # Download data
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        
        if df.empty:
            st.error(f"No data found for ticker: {ticker}")
            st.stop()
        
        data_downloaded = True
    except Exception as e:
        st.error(f"Error downloading data: {str(e)}")
        data_downloaded = False

if data_downloaded:
    # Display basic statistics
    st.sidebar.success(f"✅ Data loaded successfully!")
    st.sidebar.info(f"**Data Range:** {df.index[0].date()} to {df.index[-1].date()}\n**Total Days:** {len(df)}")
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🔍 EDA", "🤖 Model Results", "💡 Predictions"])
    
    # ====================
    # TAB 1: DATA OVERVIEW
    # ====================
    with tab1:
        st.subheader("Data Preview")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Current Price", f"${df['Close'].iloc[-1]:.2f}", f"{((df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0] * 100):.2f}%")
        
        with col2:
            st.metric("Average Price", f"${df['Close'].mean():.2f}", f"Std Dev: ${df['Close'].std():.2f}")
        
        st.dataframe(df.tail(10), use_container_width=True)
        
        # Price statistics
        st.subheader("Price Statistics")
        stats_df = pd.DataFrame({
            'Metric': ['Open', 'High', 'Low', 'Close'],
            'Min': [df['Open'].min(), df['High'].min(), df['Low'].min(), df['Close'].min()],
            'Max': [df['Open'].max(), df['High'].max(), df['Low'].max(), df['Close'].max()],
            'Mean': [df['Open'].mean(), df['High'].mean(), df['Low'].mean(), df['Close'].mean()],
            'Std Dev': [df['Open'].std(), df['High'].std(), df['Low'].std(), df['Close'].std()]
        })
        st.dataframe(stats_df, use_container_width=True)
    
    # ====================
    # TAB 2: EXPLORATORY DATA ANALYSIS
    # ====================
    with tab2:
        st.subheader("Price Time Series")
        st.write("""
        **What this shows:** The dark blue line represents the daily closing price of the stock. The light blue shaded area shows the range between the daily high and low prices, giving you a sense of daily volatility.
        - **Higher volatility** (wider shaded area) = more price swings during the day
        - **Trends:** Look for upward or downward patterns over time
        """)
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df.index, df['Close'], linewidth=2, color='black', label='Close Price')
        ax.fill_between(df.index, df['Low'], df['High'], alpha=0.2, color='red', label='High-Low Range')
        ax.set_xlabel('Date', fontweight='bold')
        ax.set_ylabel('Price ($)', fontweight='bold')
        ax.set_title(f'{ticker} Stock Price ({df.index[0].date()} to {df.index[-1].date()})', fontweight='bold', fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Trading Volume")
            st.write("""
            **What this shows:** The number of shares traded each day. High volume indicates strong investor interest, while low volume suggests less trading activity.
            - **High volume bars** = Many buyers/sellers, potentially significant price moves
            - **Low volume bars** = Less trading activity
            """)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(df.index, df['Volume'], alpha=0.6, color='orange', width=1)
            ax.set_xlabel('Date', fontweight='bold')
            ax.set_ylabel('Volume', fontweight='bold')
            ax.set_title('Trading Volume Over Time', fontweight='bold')
            ax.grid(alpha=0.3, axis='y')
            st.pyplot(fig, use_container_width=True)
        
        with col2:
            st.subheader("Price Distribution")
            st.write("""
            **What this shows:** A box plot comparing the typical range of prices for each category.
            - **Red line** = Median (middle value)
            - **Box** = Middle 50% of data (interquartile range)
            - **Whiskers** = Extreme values (min/max)
            - Wider boxes = more price variability
            """)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.boxplot([df['Open'], df['High'], df['Low'], df['Close']], 
                      tick_labels=['Open', 'High', 'Low', 'Close'],
                      patch_artist=True,
                      boxprops=dict(facecolor='lightblue', alpha=0.7),
                      medianprops=dict(color='red', linewidth=2))
            ax.set_ylabel('Price ($)', fontweight='bold')
            ax.set_title('Price Distribution', fontweight='bold')
            ax.grid(alpha=0.3, axis='y')
            st.pyplot(fig, use_container_width=True)
        
        st.subheader("Daily Returns Distribution")
        st.write("""
        **What this shows:** The percentage change in stock price each day. This helps you understand how volatile the stock is.
        - **Red line** = Average daily return (typical daily change)
        - **Blue line** = Median return (middle value)
        - **Distribution shape:** A narrow, peaked histogram = consistent returns. A wide, flat histogram = high volatility
        - **Centered at 0%** means prices go up and down equally on average
        - **Negative returns** = Price went down that day | **Positive returns** = Price went up
        """)
        daily_returns = df['Close'].pct_change().dropna() * 100
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.hist(daily_returns, bins=50, color='green', alpha=0.7, edgecolor='darkgreen')
        ax.axvline(daily_returns.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {daily_returns.mean():.3f}%')
        ax.axvline(daily_returns.median(), color='blue', linestyle='--', linewidth=2, label=f'Median: {daily_returns.median():.3f}%')
        ax.set_xlabel('Daily Return (%)', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title('Daily Returns Distribution', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
        st.pyplot(fig, use_container_width=True)
    
    # ====================
    # FEATURE ENGINEERING & MODEL TRAINING
    # ====================
    with st.spinner("🔧 Engineering features and training models..."):
        # Feature engineering
        df_features = df.copy()
        df_features['MA_5'] = df_features['Close'].rolling(window=5).mean()
        df_features['MA_10'] = df_features['Close'].rolling(window=10).mean()
        df_features['MA_20'] = df_features['Close'].rolling(window=20).mean()
        df_features['Daily_Return'] = df_features['Close'].pct_change()
        df_features['Volatility'] = df_features['Daily_Return'].rolling(window=10).std()
        df_features['Volume_MA'] = df_features['Volume'].rolling(window=5).mean()
        df_features['HL_Range'] = df_features['High'] - df_features['Low']
        df_features['Next_Close'] = df_features['Close'].shift(-1)
        df_features['Price_Up'] = (df_features['Close'].shift(-1) > df_features['Close']).astype(int)
        df_features = df_features.dropna()
        
        # Prepare data
        feature_cols = ['Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_10', 'MA_20', 
                       'Daily_Return', 'Volatility', 'Volume_MA', 'HL_Range']
        X = df_features[feature_cols].copy()
        y_regression = df_features['Next_Close'].copy()
        y_classification = df_features['Price_Up'].copy()
        
        # Split data
        X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_regression, test_size=0.2, random_state=42)
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X, y_classification, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        scaler_clf = StandardScaler()
        X_train_clf_scaled = scaler_clf.fit_transform(X_train_clf)
        X_test_clf_scaled = scaler_clf.transform(X_test_clf)
        
        # Train models
        from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        # Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(X_train_scaled, y_train_reg)
        y_pred_lr_test = lr_model.predict(X_test_scaled)
        lr_mae = mean_absolute_error(y_test_reg, y_pred_lr_test)
        lr_rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_lr_test))
        lr_r2 = r2_score(y_test_reg, y_pred_lr_test)
        
        # Grid search for KNN
        best_k = 5
        best_acc = 0
        for k in range(3, 31, 2):
            knn_temp = KNeighborsClassifier(n_neighbors=k)
            knn_temp.fit(X_train_clf_scaled, y_train_clf)
            acc = accuracy_score(y_test_clf, knn_temp.predict(X_test_clf_scaled))
            if acc > best_acc:
                best_acc = acc
                best_k = k
        
        # Train final KNN
        knn_model = KNeighborsClassifier(n_neighbors=best_k)
        knn_model.fit(X_train_clf_scaled, y_train_clf)
        y_pred_knn_test = knn_model.predict(X_test_clf_scaled)
        knn_acc = accuracy_score(y_test_clf, y_pred_knn_test)
        knn_prec = precision_score(y_test_clf, y_pred_knn_test, zero_division=0)
        knn_recall = recall_score(y_test_clf, y_pred_knn_test, zero_division=0)
        knn_f1 = f1_score(y_test_clf, y_pred_knn_test, zero_division=0)
    
    # ====================
    # TAB 3: MODEL RESULTS
    # ====================
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Linear Regression Results")
            st.metric("R² Score", f"{lr_r2:.4f}")
            st.metric("MAE (Mean Absolute Error)", f"${lr_mae:.2f}")
            st.metric("RMSE (Root Mean Squared Error)", f"${lr_rmse:.2f}")
        
        with col2:
            st.subheader("🎯 KNN Classification Results (k={})".format(best_k))
            st.metric("Accuracy", f"{knn_acc:.4f} ({knn_acc*100:.2f}%)")
            st.metric("Precision", f"{knn_prec:.4f}")
            st.metric("Recall", f"{knn_recall:.4f}")
            st.metric("F1-Score", f"{knn_f1:.4f}")
        
        # Model comparison visualization
        st.subheader("Model Comparison")
        st.write("""
        **What this shows:** How well each model performs on test data.
        - **Linear Regression (R² Score):** How accurately the model predicts exact prices (0-1 scale, higher is better)
        - **KNN Classification (Accuracy):** How often the model correctly predicts if price goes UP or DOWN (0-1 scale, higher is better)
        - **Score of 1.0** = Perfect predictions | **Score of 0.5** = Random guessing | **Score of 0.0** = Completely wrong
        """)
        fig, ax = plt.subplots(figsize=(10, 6))
        models = ['Linear Regression\n(R² Score)', 'KNN Classification\n(Accuracy)']
        scores = [lr_r2, knn_acc]
        colors = ['skyblue', 'orange']
        bars = ax.bar(models, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=12)
        ax.set_ylim([0, 1.1])
        ax.grid(alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        st.pyplot(fig, use_container_width=True)
    
    # ====================
    # TAB 4: MAKE PREDICTIONS
    # ====================
    with tab4:
        st.subheader("Predictions")
        
        st.info("**Note:** Predictions are based on historical data. For demonstration purposes only. Not financial advice.")
        
        # Get latest features
        latest_features = X.iloc[-1:].values
        latest_features_scaled = scaler.transform(latest_features)
        latest_features_scaled_clf = scaler_clf.transform(latest_features)
        
        # Make predictions
        lr_prediction = lr_model.predict(latest_features_scaled)[0]
        knn_prediction = knn_model.predict(latest_features_scaled_clf)[0]
        knn_probability = knn_model.predict_proba(latest_features_scaled_clf)[0]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Current Price")
            st.metric("Last Close", f"${df['Close'].iloc[-1]:.2f}")
        
        with col2:
            st.subheader("Linear Regression Prediction")
            change = lr_prediction - df['Close'].iloc[-1]
            change_pct = (change / df['Close'].iloc[-1]) * 100
            st.metric("Next Day Price", f"${lr_prediction:.2f}", f"{change_pct:+.2f}%")
        
        with col3:
            st.subheader("KNN Classification Prediction")
            direction = "📈 UP" if knn_prediction == 1 else "📉 DOWN"
            confidence = max(knn_probability) * 100
            st.metric("Direction", direction, f"Confidence: {confidence:.1f}%")
        
        # Detailed prediction info
        st.subheader("Detailed Prediction Analysis")
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            st.write("**Linear Regression Prediction Details:**")
            st.write(f"- **Predicted Next Close:** ${lr_prediction:.2f}")
            st.write(f"- **Current Close:** ${df['Close'].iloc[-1]:.2f}")
            st.write(f"- **Expected Change:** ${change:.2f} ({change_pct:+.2f}%)")
            st.write(f"- **Model R² Score:** {lr_r2:.4f}")
        
        with pred_col2:
            st.write("**KNN Classification Prediction Details:**")
            st.write(f"- **Predicted Direction:** {'UP ⬆️' if knn_prediction == 1 else 'DOWN ⬇️'}")
            st.write(f"- **UP Probability:** {knn_probability[1]*100:.1f}%")
            st.write(f"- **DOWN Probability:** {knn_probability[0]*100:.1f}%")
            st.write(f"- **Optimal k Parameter:** {best_k}")
            st.write(f"- **Model Accuracy:** {knn_acc*100:.2f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>📊 Stock Price Prediction Dashboard | Built with Streamlit</p>
    <p style='font-size: 0.8em; color: gray;'>Disclaimer: This is for educational purposes only. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)
