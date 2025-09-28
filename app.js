<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Titanic Survival Predictor</title>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@3.18.0"></script>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-vis@1.5.1"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .section { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
        button { margin: 5px; padding: 8px 15px; background: #007cba; color: white; border: none; border-radius: 3px; cursor: pointer; }
        button:disabled { background: #ccc; cursor: not-allowed; }
        table { border-collapse: collapse; margin: 10px 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        .slider-container { margin: 10px 0; }
        input[type="range"] { width: 300px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Titanic Survival Predictor</h1>
        
        <!-- Data Loading Section -->
        <div class="section">
            <h2>1. Load Data</h2>
            <div>
                <label>Training CSV: <input type="file" id="train-file" accept=".csv"></label>
                <label>Test CSV: <input type="file" id="test-file" accept=".csv"></label>
                <button onclick="loadData()">Load Data</button>
            </div>
            <div id="data-status"></div>
        </div>

        <!-- Data Inspection Section -->
        <div class="section">
            <h2>2. Inspect Data</h2>
            <button id="inspect-btn" onclick="inspectData()" disabled>Inspect Data</button>
            <div id="data-preview"></div>
            <div id="data-stats"></div>
            <div id="charts"></div>
        </div>

        <!-- Preprocessing Section -->
        <div class="section">
            <h2>3. Preprocess Data</h2>
            <div>
                <label><input type="checkbox" id="add-family-features" checked> Add Family Size Features</label>
            </div>
            <button id="preprocess-btn" onclick="preprocessData()" disabled>Preprocess Data</button>
            <div id="preprocessing-output"></div>
        </div>

        <!-- Model Creation Section -->
        <div class="section">
            <h2>4. Create Model</h2>
            <button id="create-model-btn" onclick="createModel()" disabled>Create Model</button>
            <div id="model-summary"></div>
        </div>

        <!-- Training Section -->
        <div class="section">
            <h2>5. Train Model</h2>
            <button id="train-btn" onclick="trainModel()" disabled>Train Model</button>
            <div id="training-status"></div>
        </div>

        <!-- Evaluation Section -->
        <div class="section">
            <h2>6. Evaluate Model</h2>
            <div class="slider-container">
                <label>Classification Threshold: 
                    <span id="threshold-value">0.50</span>
                    <input type="range" id="threshold-slider" min="0" max="1" step="0.01" value="0.5" disabled>
                </label>
            </div>
            <div id="confusion-matrix"></div>
            <div id="performance-metrics"></div>
        </div>

        <!-- Prediction Section -->
        <div class="section">
            <h2>7. Make Predictions</h2>
            <button id="predict-btn" onclick="predict()" disabled>Predict on Test Data</button>
            <div id="prediction-output"></div>
        </div>

        <!-- Export Section -->
        <div class="section">
            <h2>8. Export Results</h2>
            <button id="export-btn" onclick="exportResults()" disabled>Export Results</button>
            <div id="export-status"></div>
        </div>
    </div>

    <script>
        // Global variables
        let trainData = null;
        let testData = null;
        let preprocessedTrainData = null;
        let preprocessedTestData = null;
        let model = null;
        let trainingHistory = null;
        let validationData = null;
        let validationLabels = null;
        let validationPredictions = null;
        let testPredictions = null;

        // Schema configuration - change these for different datasets
        const TARGET_FEATURE = 'Survived'; // Binary classification target
        const ID_FEATURE = 'PassengerId'; // Identifier to exclude from features
        const NUMERICAL_FEATURES = ['Age', 'Fare', 'SibSp', 'Parch']; // Numerical features
        const CATEGORICAL_FEATURES = ['Pclass', 'Sex', 'Embarked']; // Categorical features

        // Load data from uploaded CSV files
        async function loadData() {
            const trainFile = document.getElementById('train-file').files[0];
            const testFile = document.getElementById('test-file').files[0];
            
            if (!trainFile || !testFile) {
                alert('Please upload both training and test CSV files.');
                return;
            }
            
            const statusDiv = document.getElementById('data-status');
            statusDiv.innerHTML = 'Loading data...';
            
            try {
                // Load training data
                const trainText = await readFile(trainFile);
                trainData = parseCSV(trainText);
                
                // Load test data
                const testText = await readFile(testFile);
                testData = parseCSV(testText);
                
                statusDiv.innerHTML = `Data loaded successfully! Training: ${trainData.length} samples, Test: ${testData.length} samples`;
                
                // Enable the inspect button
                document.getElementById('inspect-btn').disabled = false;
            } catch (error) {
                statusDiv.innerHTML = `Error loading data: ${error.message}`;
                console.error(error);
            }
        }

        // Read file as text
        function readFile(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = e => resolve(e.target.result);
                reader.onerror = e => reject(new Error('Failed to read file'));
                reader.readAsText(file);
            });
        }

        // Parse CSV text to array of objects with proper comma handling
        function parseCSV(csvText) {
            const lines = csvText.split('\n').filter(line => line.trim() !== '');
            if (lines.length === 0) return [];
            
            // Parse headers first
            const headers = parseCSVLine(lines[0]);
            
            return lines.slice(1).map(line => {
                const values = parseCSVLine(line);
                const obj = {};
                headers.forEach((header, i) => {
                    // Handle missing values (empty strings or undefined)
                    const value = i < values.length ? values[i] : '';
                    obj[header] = value === '' ? null : value;
                    
                    // Convert numerical values to numbers if possible
                    if (!isNaN(obj[header]) && obj[header] !== null && obj[header] !== '') {
                        obj[header] = parseFloat(obj[header]);
                    }
                });
                return obj;
            });
        }

        // Helper function to parse a single CSV line, handling quoted fields with commas
        function parseCSVLine(line) {
            const result = [];
            let current = '';
            let inQuotes = false;
            let quoteChar = '"';
            
            for (let i = 0; i < line.length; i++) {
                const char = line[i];
                
                if (char === quoteChar) {
                    // Handle escaped quotes (two consecutive quotes)
                    if (inQuotes && i + 1 < line.length && line[i + 1] === quoteChar) {
                        current += quoteChar;
                        i++; // Skip next quote
                    } else {
                        inQuotes = !inQuotes;
                    }
                } else if (char === ',' && !inQuotes) {
                    // End of field
                    result.push(current.trim());
                    current = '';
                } else {
                    current += char;
                }
            }
            
            // Add the last field
            result.push(current.trim());
            
            return result;
        }

        // Inspect the loaded data
        function inspectData() {
            if (!trainData || trainData.length === 0) {
                alert('Please load data first.');
                return;
            }
            
            // Show data preview
            const previewDiv = document.getElementById('data-preview');
            previewDiv.innerHTML = '<h3>Data Preview (First 10 Rows)</h3>';
            previewDiv.appendChild(createPreviewTable(trainData.slice(0, 10)));
            
            // Calculate and show data statistics
            const statsDiv = document.getElementById('data-stats');
            statsDiv.innerHTML = '<h3>Data Statistics</h3>';
            
            const shapeInfo = `Dataset shape: ${trainData.length} rows x ${Object.keys(trainData[0]).length} columns`;
            const survivalCount = trainData.filter(row => row[TARGET_FEATURE] === 1).length;
            const survivalRate = (survivalCount / trainData.length * 100).toFixed(2);
            const targetInfo = `Survival rate: ${survivalCount}/${trainData.length} (${survivalRate}%)`;
            
            // Calculate missing values percentage for each feature
            let missingInfo = '<h4>Missing Values Percentage:</h4><ul>';
            Object.keys(trainData[0]).forEach(feature => {
                const missingCount = trainData.filter(row => row[feature] === null || row[feature] === undefined).length;
                const missingPercent = (missingCount / trainData.length * 100).toFixed(2);
                missingInfo += `<li>${feature}: ${missingPercent}%</li>`;
            });
            missingInfo += '</ul>';
            
            statsDiv.innerHTML += `<p>${shapeInfo}</p><p>${targetInfo}</p>${missingInfo}`;
            
            // Create visualizations
            createVisualizations();
            
            // Enable the preprocess button
            document.getElementById('preprocess-btn').disabled = false;
        }

        // Create a preview table from data
        function createPreviewTable(data) {
            const table = document.createElement('table');
            
            // Create header row
            const headerRow = document.createElement('tr');
            Object.keys(data[0]).forEach(key => {
                const th = document.createElement('th');
                th.textContent = key;
                headerRow.appendChild(th);
            });
            table.appendChild(headerRow);
            
            // Create data rows
            data.forEach(row => {
                const tr = document.createElement('tr');
                Object.values(row).forEach(value => {
                    const td = document.createElement('td');
                    td.textContent = value !== null ? value : 'NULL';
                    tr.appendChild(td);
                });
                table.appendChild(tr);
            });
            
            return table;
        }

        // Create visualizations using tfjs-vis
        function createVisualizations() {
            const chartsDiv = document.getElementById('charts');
            chartsDiv.innerHTML = '<h3>Data Visualizations</h3>';
            
            // Survival by Sex
            const survivalBySex = {};
            trainData.forEach(row => {
                if (row.Sex && row.Survived !== undefined) {
                    if (!survivalBySex[row.Sex]) {
                        survivalBySex[row.Sex] = { survived: 0, total: 0 };
                    }
                    survivalBySex[row.Sex].total++;
                    if (row.Survived === 1) {
                        survivalBySex[row.Sex].survived++;
                    }
                }
            });
            
            const sexData = Object.entries(survivalBySex).map(([sex, stats]) => ({
                sex,
                survivalRate: (stats.survived / stats.total) * 100
            }));
            
            tfvis.render.barchart(
                { name: 'Survival Rate by Sex', tab: 'Charts' },
                sexData.map(d => ({ x: d.sex, y: d.survivalRate })),
                { xLabel: 'Sex', yLabel: 'Survival Rate (%)' }
            );
            
            // Survival by Pclass
            const survivalByPclass = {};
            trainData.forEach(row => {
                if (row.Pclass !== undefined && row.Survived !== undefined) {
                    if (!survivalByPclass[row.Pclass]) {
                        survivalByPclass[row.Pclass] = { survived: 0, total: 0 };
                    }
                    survivalByPclass[row.Pclass].total++;
                    if (row.Survived === 1) {
                        survivalByPclass[row.Pclass].survived++;
                    }
                }
            });
            
            const pclassData = Object.entries(survivalByPclass).map(([pclass, stats]) => ({
                pclass: `Class ${pclass}`,
                survivalRate: (stats.survived / stats.total) * 100
            }));
            
            tfvis.render.barchart(
                { name: 'Survival Rate by Passenger Class', tab: 'Charts' },
                pclassData.map(d => ({ x: d.pclass, y: d.survivalRate })),
                { xLabel: 'Passenger Class', yLabel: 'Survival Rate (%)' }
            );
            
            chartsDiv.innerHTML += '<p>Charts are displayed in the tfjs-vis visor. Click the button in the bottom right to view.</p>';
        }

        // Preprocess the data
        function preprocessData() {
            if (!trainData || !testData) {
                alert('Please load data first.');
                return;
            }
            
            const outputDiv = document.getElementById('preprocessing-output');
            outputDiv.innerHTML = 'Preprocessing data...';
            
            try {
                // Calculate imputation values from training data
                const ageMedian = calculateMedian(trainData.map(row => row.Age).filter(age => age !== null));
                const fareMedian = calculateMedian(trainData.map(row => row.Fare).filter(fare => fare !== null));
                const embarkedMode = calculateMode(trainData.map(row => row.Embarked).filter(e => e !== null));
                
                // Preprocess training data
                preprocessedTrainData = {
                    features: [],
                    labels: []
                };
                
                trainData.forEach(row => {
                    const features = extractFeatures(row, ageMedian, fareMedian, embarkedMode);
                    preprocessedTrainData.features.push(features);
                    preprocessedTrainData.labels.push(row[TARGET_FEATURE]);
                });
                
                // Preprocess test data
                preprocessedTestData = {
                    features: [],
                    passengerIds: []
                };
                
                testData.forEach(row => {
                    const features = extractFeatures(row, ageMedian, fareMedian, embarkedMode);
                    preprocessedTestData.features.push(features);
                    preprocessedTestData.passengerIds.push(row[ID_FEATURE]);
                });
                
                // Convert to tensors
                preprocessedTrainData.features = tf.tensor2d(preprocessedTrainData.features);
                preprocessedTrainData.labels = tf.tensor1d(preprocessedTrainData.labels);
                
                outputDiv.innerHTML = `
                    <p>Preprocessing completed!</p>
                    <p>Training features shape: ${preprocessedTrainData.features.shape}</p>
                    <p>Training labels shape: ${preprocessedTrainData.labels.shape}</p>
                    <p>Test features shape: [${preprocessedTestData.features.length}, ${preprocessedTestData.features[0] ? preprocessedTestData.features[0].length : 0}]</p>
                `;
                
                // Enable the create model button
                document.getElementById('create-model-btn').disabled = false;
            } catch (error) {
                outputDiv.innerHTML = `Error during preprocessing: ${error.message}`;
                console.error(error);
            }
        }

        // Extract features from a row with imputation and normalization
        function extractFeatures(row, ageMedian, fareMedian, embarkedMode) {
            // Impute missing values
            const age = row.Age !== null ? row.Age : ageMedian;
            const fare = row.Fare !== null ? row.Fare : fareMedian;
            const embarked = row.Embarked !== null ? row.Embarked : embarkedMode;
            
            // Standardize numerical features
            const standardizedAge = (age - ageMedian) / (calculateStdDev(trainData.map(r => r.Age).filter(a => a !== null)) || 1);
            const standardizedFare = (fare - fareMedian) / (calculateStdDev(trainData.map(r => r.Fare).filter(f => f !== null)) || 1);
            
            // One-hot encode categorical features
            const pclassOneHot = oneHotEncode(row.Pclass, [1, 2, 3]); // Pclass values: 1, 2, 3
            const sexOneHot = oneHotEncode(row.Sex, ['male', 'female']);
            const embarkedOneHot = oneHotEncode(embarked, ['C', 'Q', 'S']);
            
            // Start with numerical features
            let features = [
                standardizedAge,
                standardizedFare,
                row.SibSp || 0,
                row.Parch || 0
            ];
            
            // Add one-hot encoded features
            features = features.concat(pclassOneHot, sexOneHot, embarkedOneHot);
            
            // Add optional family features if enabled
            if (document.getElementById('add-family-features').checked) {
                const familySize = (row.SibSp || 0) + (row.Parch || 0) + 1;
                const isAlone = familySize === 1 ? 1 : 0;
                features.push(familySize, isAlone);
            }
            
            return features;
        }

        // Calculate median of an array
        function calculateMedian(values) {
            if (values.length === 0) return 0;
            
            values.sort((a, b) => a - b);
            const half = Math.floor(values.length / 2);
            
            if (values.length % 2 === 0) {
                return (values[half - 1] + values[half]) / 2;
            }
            
            return values[half];
        }

        // Calculate mode of an array
        function calculateMode(values) {
            if (values.length === 0) return null;
            
            const frequency = {};
            let maxCount = 0;
            let mode = null;
            
            values.forEach(value => {
                frequency[value] = (frequency[value] || 0) + 1;
                if (frequency[value] > maxCount) {
                    maxCount = frequency[value];
                    mode = value;
                }
            });
            
            return mode;
        }

        // Calculate standard deviation of an array
        function calculateStdDev(values) {
            if (values.length === 0) return 0;
            
            const mean = values.reduce((sum, val) => sum + val, 0) / values.length;
            const squaredDiffs = values.map(value => Math.pow(value - mean, 2));
            const variance = squaredDiffs.reduce((sum, val) => sum + val, 0) / values.length;
            return Math.sqrt(variance);
        }

        // One-hot encode a value
        function oneHotEncode(value, categories) {
            const encoding = new Array(categories.length).fill(0);
            const index = categories.indexOf(value);
            if (index !== -1) {
                encoding[index] = 1;
            }
            return encoding;
        }

        // Create the model
        function createModel() {
            if (!preprocessedTrainData) {
                alert('Please preprocess data first.');
                return;
            }
            
            const inputShape = preprocessedTrainData.features.shape[1];
            
            // Create a sequential model
            model = tf.sequential();
            
            // Add layers
            model.add(tf.layers.dense({
                units: 16,
                activation: 'relu',
                inputShape: [inputShape]
            }));
            
            model.add(tf.layers.dense({
                units: 1,
                activation: 'sigmoid'
            }));
            
            // Compile the model
            model.compile({
                optimizer: 'adam',
                loss: 'binaryCrossentropy',
                metrics: ['accuracy']
            });
            
            // Display model summary
            const summaryDiv = document.getElementById('model-summary');
            summaryDiv.innerHTML = '<h3>Model Summary</h3>';
            
            // Simple summary since tfjs doesn't have a built-in summary function for the browser
            let summaryText = '<ul>';
            model.layers.forEach((layer, i) => {
                summaryText += `<li>Layer ${i+1}: ${layer.getClassName()} - Output Shape: ${JSON.stringify(layer.outputShape)}</li>`;
            });
            summaryText += '</ul>';
            summaryText += `<p>Total parameters: ${model.countParams()}</p>`;
            summaryDiv.innerHTML += summaryText;
            
            // Enable the train button
            document.getElementById('train-btn').disabled = false;
        }

        // Train the model
        async function trainModel() {
            if (!model || !preprocessedTrainData) {
                alert('Please create model first.');
                return;
            }
            
            const statusDiv = document.getElementById('training-status');
            statusDiv.innerHTML = 'Training model...';
            
            try {
                // Split training data into train and validation sets (80/20)
                const splitIndex = Math.floor(preprocessedTrainData.features.shape[0] * 0.8);
                
                const trainFeatures = preprocessedTrainData.features.slice(0, splitIndex);
                const trainLabels = preprocessedTrainData.labels.slice(0, splitIndex);
                
                const valFeatures = preprocessedTrainData.features.slice(splitIndex);
                const valLabels = preprocessedTrainData.labels.slice(splitIndex);
                
                // Store validation data for later evaluation
                validationData = valFeatures;
                validationLabels = valLabels;
                
                // Train the model
                trainingHistory = await model.fit(trainFeatures, trainLabels, {
                    epochs: 50,
                    batchSize: 32,
                    validationData: [valFeatures, valLabels],
                    callbacks: {
                        onEpochEnd: (epoch, logs) => {
                            statusDiv.innerHTML = `Epoch ${epoch + 1}/50 - loss: ${logs.loss.toFixed(4)}, acc: ${logs.acc.toFixed(4)}, val_loss: ${logs.val_loss.toFixed(4)}, val_acc: ${logs.val_acc.toFixed(4)}`;
                        }
                    }
                });
                
                statusDiv.innerHTML += '<p>Training completed!</p>';
                
                // Make predictions on validation set for evaluation
                validationPredictions = model.predict(validationData);
                
                // Enable the threshold slider and evaluation
                document.getElementById('threshold-slider').disabled = false;
                document.getElementById('threshold-slider').addEventListener('input', updateMetrics);
                
                // Enable the predict button
                document.getElementById('predict-btn').disabled = false;
                
                // Calculate initial metrics
                updateMetrics();
            } catch (error) {
                statusDiv.innerHTML = `Error during training: ${error.message}`;
                console.error(error);
            }
        }

        // Update metrics based on threshold
        async function updateMetrics() {
            if (!validationPredictions || !validationLabels) return;
            
            const threshold = parseFloat(document.getElementById('threshold-slider').value);
            document.getElementById('threshold-value').textContent = threshold.toFixed(2);
            
            try {
                // Calculate confusion matrix
                const predVals = await validationPredictions.array();
                const trueVals = await validationLabels.array();
                
                let tp = 0, tn = 0, fp = 0, fn = 0;
                
                for (let i = 0; i < predVals.length; i++) {
                    const prediction = predVals[i] >= threshold ? 1 : 0;
                    const actual = trueVals[i];
                    
                    if (prediction === 1 && actual === 1) tp++;
                    else if (prediction === 0 && actual === 0) tn++;
                    else if (prediction === 1 && actual === 0) fp++;
                    else if (prediction === 0 && actual === 1) fn++;
                }
                
                // Update confusion matrix display
                const cmDiv = document.getElementById('confusion-matrix');
                if (cmDiv) {
                    cmDiv.innerHTML = `
                        <h4>Confusion Matrix</h4>
                        <table style="border-collapse: collapse; margin: 10px 0;">
                            <tr>
                                <th style="border: 1px solid #ddd; padding: 8px;"></th>
                                <th style="border: 1px solid #ddd; padding: 8px; background: #f0f0f0;">Predicted Positive</th>
                                <th style="border: 1px solid #ddd; padding: 8px; background: #f0f0f0;">Predicted Negative</th>
                            </tr>
                            <tr>
                                <th style="border: 1px solid #ddd; padding: 8px; background: #f0f0f0;">Actual Positive</th>
                                <td style="border: 1px solid #ddd; padding: 8px; text-align: center; background: #e8f5e8;">${tp}</td>
                                <td style="border: 1px solid #ddd; padding: 8px; text-align: center; background: #ffe8e8;">${fn}</td>
                            </tr>
                            <tr>
                                <th style="border: 1px solid #ddd; padding: 8px; background: #f0f0f0;">Actual Negative</th>
                                <td style="border: 1px solid #ddd; padding: 8px; text-align: center; background: #ffe8e8;">${fp}</td>
                                <td style="border: 1px solid #ddd; padding: 8px; text-align: center; background: #e8f5e8;">${tn}</td>
                            </tr>
                        </table>
                    `;
                }
                
                // Calculate performance metrics
                const precision = tp / (tp + fp) || 0;
                const recall = tp / (tp + fn) || 0;
                const f1 = 2 * (precision * recall) / (precision + recall) || 0;
                const accuracy = (tp + tn) / (tp + tn + fp + fn) || 0;
                
                // Update performance metrics display
                const metricsDiv = document.getElementById('performance-metrics');
                if (metricsDiv) {
                    metricsDiv.innerHTML = `
                        <h4>Performance Metrics</h4>
                        <table style="border-collapse: collapse; margin: 10px 0;">
                            <tr>
                                <td style="border: 1px solid #ddd; padding: 8px; font-weight: bold;">Accuracy:</td>
                                <td style="border: 1px solid #ddd; padding: 8px;">${(accuracy * 100).toFixed(2)}%</td>
                            </tr>
                            <tr>
                                <td style="border: 1px solid #ddd; padding: 8px; font-weight: bold;">Precision:</td>
                                <td style="border: 1px solid #ddd; padding: 8px;">${precision.toFixed(4)}</td>
                            </tr>
                            <tr>
                                <td style="border: 1px solid #ddd; padding: 8px; font-weight: bold;">Recall:</td>
                                <td style="border: 1px solid #ddd; padding: 8px;">${recall.toFixed(4)}</td>
                            </tr>
                            <tr>
                                <td style="border: 1px solid #ddd; padding: 8px; font-weight: bold;">F1 Score:</td>
                                <td style="border: 1px solid #ddd; padding: 8px;">${f1.toFixed(4)}</td>
                            </tr>
                        </table>
                    `;
                }
                
                // Calculate and plot ROC curve
                await plotROC(trueVals, predVals);
            } catch (error) {
                console.error('Error updating metrics:', error);
            }
        }

        // Plot ROC curve
        async function plotROC(trueLabels, predictions) {
            // Calculate TPR and FPR for different thresholds
            const thresholds = Array.from({ length: 100 }, (_, i) => i / 100);
            const rocData = [];
            
            thresholds.forEach(threshold => {
                let tp = 0, fn = 0, fp = 0, tn = 0;
                
                for (let i = 0; i < predictions.length; i++) {
                    const prediction = predictions[i] >= threshold ? 1 : 0;
                    const actual = trueLabels[i];
                    
                    if (actual === 1) {
                        if (prediction === 1) tp++;
                        else fn++;
                    } else {
                        if (prediction === 1) fp++;
                        else tn++;
                    }
                }
                
                const tpr = tp / (tp + fn) || 0;
                const fpr = fp / (fp + tn) || 0;
                
                rocData.push({ threshold, fpr, tpr });
            });
            
            // Calculate AUC (approximate using trapezoidal rule)
            let auc = 0;
            for (let i = 1; i < rocData.length; i++) {
                auc += (rocData[i].fpr - rocData[i-1].fpr) * (rocData[i].tpr + rocData[i-1].tpr) / 2;
            }
            
            // Plot ROC curve
            tfvis.render.linechart(
                { name: 'ROC Curve', tab: 'Evaluation' },
                { values: rocData.map(d => ({ x: d.fpr, y: d.tpr })) },
                { 
                    xLabel: 'False Positive Rate', 
                    yLabel: 'True Positive Rate',
                    series: ['ROC Curve'],
                    width: 400,
                    height: 400
                }
            );
            
            // Add AUC to performance metrics
            const metricsDiv = document.getElementById('performance-metrics');
            if (metricsDiv) {
                metricsDiv.innerHTML += `<p><strong>AUC:</strong> ${auc.toFixed(4)}</p>`;
            }
        }

        // Predict on test data
        async function predict() {
            if (!model || !preprocessedTestData) {
                alert('Please train model first.');
                return;
            }
            
            const outputDiv = document.getElementById('prediction-output');
            outputDiv.innerHTML = 'Making predictions...';
            
            try {
                // Convert test features to tensor
                const testFeatures = tf.tensor2d(preprocessedTestData.features);
                
                // Make predictions
                testPredictions = model.predict(testFeatures);
                const predValues = await testPredictions.array();
                
                // Create prediction results
                const results = preprocessedTestData.passengerIds.map((id, i) => ({
                    PassengerId: id,
                    Survived: predValues[i] >= 0.5 ? 1 : 0,
                    Probability: predValues[i]
                }));
                
                // Show first 10 predictions
                outputDiv.innerHTML = '<h3>Prediction Results (First 10 Rows)</h3>';
                outputDiv.appendChild(createPredictionTable(results.slice(0, 10)));
                
                outputDiv.innerHTML += `<p>Predictions completed! Total: ${results.length} samples</p>`;
                
                // Enable the export button
                document.getElementById('export-btn').disabled = false;
            } catch (error) {
                outputDiv.innerHTML = `Error during prediction: ${error.message}`;
                console.error(error);
            }
        }

        // Create prediction table
        function createPredictionTable(data) {
            const table = document.createElement('table');
            
            // Create header row
            const headerRow = document.createElement('tr');
            ['PassengerId', 'Survived', 'Probability'].forEach(header => {
                const th = document.createElement('th');
                th.textContent = header;
                headerRow.appendChild(th);
            });
            table.appendChild(headerRow);
            
            // Create data rows
            data.forEach(row => {
                const tr = document.createElement('tr');
                ['PassengerId', 'Survived', 'Probability'].forEach(key => {
                    const td = document.createElement('td');
                    td.textContent = key === 'Probability' ? row[key].toFixed(4) : row[key];
                    tr.appendChild(td);
                });
                table.appendChild(tr);
            });
            
            return table;
        }

        // Export results
        async function exportResults() {
            if (!testPredictions || !preprocessedTestData) {
                alert('Please make predictions first.');
                return;
            }
            
            const statusDiv = document.getElementById('export-status');
            statusDiv.innerHTML = 'Exporting results...';
            
            try {
                // Get predictions
                const predValues = await testPredictions.array();
                
                // Create submission CSV (PassengerId, Survived)
                let submissionCSV = 'PassengerId,Survived\n';
                preprocessedTestData.passengerIds.forEach((id, i) => {
                    submissionCSV += `${id},${predValues[i] >= 0.5 ? 1 : 0}\n`;
                });
                
                // Create probabilities CSV (PassengerId, Probability)
                let probabilitiesCSV = 'PassengerId,Probability\n';
                preprocessedTestData.passengerIds.forEach((id, i) => {
                    probabilitiesCSV += `${id},${predValues[i].toFixed(6)}\n`;
                });
                
                // Create download links
                const submissionLink = document.createElement('a');
                submissionLink.href = URL.createObjectURL(new Blob([submissionCSV], { type: 'text/csv' }));
                submissionLink.download = 'submission.csv';
                
                const probabilitiesLink = document.createElement('a');
                probabilitiesLink.href = URL.createObjectURL(new Blob([probabilitiesCSV], { type: 'text/csv' }));
                probabilitiesLink.download = 'probabilities.csv';
                
                // Trigger downloads
                submissionLink.click();
                probabilitiesLink.click();
                
                // Save model
                await model.save('downloads://titanic-tfjs-model');
                
                statusDiv.innerHTML = `
                    <p>Export completed!</p>
                    <p>Downloaded: submission.csv (Kaggle submission format)</p>
                    <p>Downloaded: probabilities.csv (Prediction probabilities)</p>
                    <p>Model saved to browser downloads</p>
                `;
            } catch (error) {
                statusDiv.innerHTML = `Error during export: ${error.message}`;
                console.error(error);
            }
        }
    </script>
</body>
</html>
