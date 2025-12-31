# SALSTM - Sentiment Analysis with LSTM

A sentiment analysis project using LSTM neural networks with TensorFlow/Keras to classify text sentiment as positive or negative.

## About

This project implements a deep learning approach to sentiment analysis using Long Short-Term Memory (LSTM) networks. The model processes text data and classifies sentiments into positive and negative categories, addressing class imbalance through upsampling techniques.

### Key Features

- **LSTM Neural Network**: Deep learning model for sequential text processing
- **Class Imbalance Handling**: Upsampling minority class to improve model performance
- **Text Preprocessing**: Tokenization, padding, and text cleaning
- **Performance Metrics**: Confusion matrix and classification reports
- **Real-time Prediction**: Test custom text inputs

### Technologies Used

- **TensorFlow/Keras**: Deep learning framework
- **scikit-learn**: Machine learning utilities and metrics
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **NLTK**: Natural language processing

## Dataset

The project uses a sentiment analysis dataset (`Sentiment.csv`) containing text samples labeled with sentiment categories. The model focuses on binary classification (positive/negative) by filtering out neutral sentiments.

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager

### Installation

1. **Download the codebase**:

2. **Create virtual environment with uv**:

   ```bash
   uv venv
   ```
3. **Activate the virtual environment**:

   ```bash
   # Windows PowerShell
   .venv\Scripts\Activate.ps1

   # Windows Command Prompt
   .venv\Scripts\activate.bat

   # Linux/Mac
   source .venv/bin/activate
   ```
4. **Initialize project and install dependencies**:

   ```bash
   uv init
   uv sync
   ```

## Usage

### Running the Model

1. **Ensure your dataset is in place**:

   - Place `Sentiment.csv` in the `input/` directory
2. **Run the main script**:

   ```bash
   python main.py
   ```

### Model Architecture

The LSTM model consists of:

- **Embedding Layer**: Converts text to dense vectors (128 dimensions)
- **Spatial Dropout**: Regularization (0.4 dropout rate)
- **LSTM Layer**: 192 units with dropout (0.4) and recurrent dropout (0.4)
- **Dense Output Layer**: 2 units with softmax activation for binary classification

### Key Parameters

- **Max Features**: 2000 (vocabulary size)
- **Embedding Dimension**: 128
- **LSTM Units**: 192
- **Batch Size**: 128
- **Sequence Length**: 29 (after padding)

## Model Performance

The model addresses class imbalance through:

- **Upsampling**: Minority class resampling
- **Class Weights**: Weighted loss function
- **Extended Training**: Multiple epoch training

### Performance Improvements

- Positive sentiment recall improved from 0.54 to 0.77
- Balanced accuracy across both sentiment classes
- Confusion matrix and classification reports for detailed evaluation

## Example Usage

```python
# Test custom text
test_text = ['keep up the good work']
prediction = model.predict(processed_text)
# Output: "positive"

test_text = ['inaccurate facts, dont vote for him']
prediction = model.predict(processed_text)
# Output: "negative"
```

## Project Structure

```text
SALSTM/
├── input/
│   ├── Sentiment.csv      # Training dataset
│   └── database.sqlite    # Additional data storage
├── src/                   # Source code modules (if any)
├── main.py               # Main training and prediction script
├── pyproject.toml        # Project dependencies and metadata
└── README.md            # Project documentation
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Original implementation inspired by Kaggle sentiment analysis competitions
- TensorFlow/Keras documentation and tutorials
- scikit-learn for preprocessing and evaluation metrics
