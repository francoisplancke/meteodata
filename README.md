
/my_dash_app
│
├── /app
│   ├── _init_.py
│   ├── server.py         # Flask/Dash server initialization
│   ├── layout.py         # Layout structure (Front-end)
│   ├── callbacks.py      # Interaction handling and updates
│   ├── /data
│   │   ├── data_loader.py # Data loading and management
│   │   ├── preprocess.py  # Data cleaning and preprocessing
│   │   └── sample_data.csv
│   ├── /components
│   │   ├── header.py      # Application header
│   │   ├── sidebar.py     # Sidebar
│   │   └── charts.py      # Custom charts
│   └── /models            #  BACK-END / Forecasting models
│       ├── model_trainer.py   # Model training and saving
│       ├── model_loader.py    # Model loading and exploitation
│       ├── forecaster.py      # Prediction functions (local API)
│       ├── lstm_model.py      # LSTM-based model
│       └── arima_model.py     # ARIMA-based model
│
├── /assets
│   ├── styles.css         # Custom CSS stylesheets
│   └── logo.png           # Logo and graphic resources
│
├── config.py             # Application configuration (settings, env variables)
├── requirements.txt      # List of required libraries
├── run.py                # Main entry point to launch the application
└── README.md             # Project documentation