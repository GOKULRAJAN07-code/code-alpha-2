// State management
let fullDataset = [];
let modelMetadata = null;
let scatterChart = null;
let importanceChart = null;
let currentXAxis = 'enginesize'; // default X-axis for scatter plot
let currentPrediction = null;

// DOM Elements
const elements = {
    brand: document.getElementById('brand'),
    carbody: document.getElementById('carbody'),
    fueltype: document.getElementById('fueltype'),
    aspiration: document.getElementById('aspiration'),
    drivewheel: document.getElementById('drivewheel'),
    
    horsepower: document.getElementById('horsepower'),
    enginesize: document.getElementById('enginesize'),
    curbweight: document.getElementById('curbweight'),
    highwaympg: document.getElementById('highwaympg'),
    
    valHorsepower: document.getElementById('val-horsepower'),
    valEnginesize: document.getElementById('val-enginesize'),
    valCurbweight: document.getElementById('val-curbweight'),
    valHighwaympg: document.getElementById('val-highwaympg'),
    
    predictedPrice: document.getElementById('predicted-price'),
    priceComparison: document.getElementById('price-comparison'),
    compArrow: document.getElementById('comp-arrow'),
    compText: document.getElementById('comp-text'),
    
    summaryBody: document.getElementById('summary-body'),
    summaryFuel: document.getElementById('summary-fuel'),
    summaryHp: document.getElementById('summary-hp'),
    
    resetBtn: document.getElementById('reset-btn')
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initApp();
    setupEventListeners();
});

async function initApp() {
    try {
        // Fetch model info and dataset
        await Promise.all([
            fetchModelInfo(),
            fetchDataset()
        ]);
        
        // Render charts
        renderScatterChart();
        renderImportanceChart();
        
        // Execute initial prediction
        updatePrediction();
    } catch (err) {
        console.error('Initialization failed:', err);
    }
}

async function fetchModelInfo() {
    try {
        const response = await fetch('/api/model-info');
        if (!response.ok) throw new Error('Failed to fetch model info');
        modelMetadata = await response.ok ? await response.json() : null;
        
        if (modelMetadata) {
            // Update model badge and metrics
            document.getElementById('header-model-name').innerText = modelMetadata.best_model;
            document.getElementById('header-model-accuracy').innerText = `${(modelMetadata.metrics.r2_score * 100).toFixed(1)}% R²`;
            
            // Populate dropdown options
            populateDropdown(elements.brand, modelMetadata.feature_lists.brands);
            populateDropdown(elements.carbody, modelMetadata.feature_lists.carbodies);
            populateDropdown(elements.fueltype, modelMetadata.feature_lists.fueltypes);
            populateDropdown(elements.aspiration, modelMetadata.feature_lists.aspirations);
            populateDropdown(elements.drivewheel, modelMetadata.feature_lists.drivewheels);
            
            // Set defaults to average values
            resetToAverages();
        }
    } catch (err) {
        console.error('Error fetching model metadata:', err);
    }
}

async function fetchDataset() {
    try {
        const response = await fetch('/api/dataset');
        if (!response.ok) throw new Error('Failed to fetch dataset');
        const resJson = await response.json();
        fullDataset = resJson.data;
    } catch (err) {
        console.error('Error fetching dataset:', err);
    }
}

function populateDropdown(selectElement, list) {
    selectElement.innerHTML = '';
    list.forEach(item => {
        const option = document.createElement('option');
        option.value = item;
        // Capitalize for display
        option.innerText = item.split('-').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' ');
        selectElement.appendChild(option);
    });
}

function resetToAverages() {
    if (!modelMetadata) return;
    const avgs = modelMetadata.averages;
    
    // Set select dropdowns
    elements.brand.value = avgs.brand;
    elements.carbody.value = avgs.carbody;
    elements.fueltype.value = avgs.fueltype;
    elements.aspiration.value = avgs.aspiration;
    elements.drivewheel.value = avgs.drivewheel;
    
    // Set sliders and text labels
    elements.horsepower.value = Math.round(avgs.horsepower);
    elements.valHorsepower.innerText = Math.round(avgs.horsepower);
    
    elements.enginesize.value = Math.round(avgs.enginesize);
    elements.valEnginesize.innerText = Math.round(avgs.enginesize);
    
    elements.curbweight.value = Math.round(avgs.curbweight);
    elements.valCurbweight.innerText = Math.round(avgs.curbweight);
    
    elements.highwaympg.value = Math.round(avgs.highwaympg);
    elements.valHighwaympg.innerText = Math.round(avgs.highwaympg);
}

function setupEventListeners() {
    // Sliders
    const sliders = ['horsepower', 'enginesize', 'curbweight', 'highwaympg'];
    sliders.forEach(key => {
        elements[key].addEventListener('input', (e) => {
            const displayId = 'val' + key.charAt(0).toUpperCase() + key.slice(1);
            elements[displayId].innerText = e.target.value;
            updatePrediction();
        });
    });

    // Dropdowns
    const dropdowns = ['brand', 'carbody', 'fueltype', 'aspiration', 'drivewheel'];
    dropdowns.forEach(key => {
        elements[key].addEventListener('change', () => {
            updatePrediction();
        });
    });

    // Reset Button
    elements.resetBtn.addEventListener('click', () => {
        resetToAverages();
        updatePrediction();
    });

    // Axis Selector Buttons for Scatter Plot
    document.querySelectorAll('.btn-axis').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.btn-axis').forEach(b => b.classList.remove('active'));
            e.currentTarget.classList.add('active');
            currentXAxis = e.currentTarget.getAttribute('data-axis');
            updateScatterChart();
        });
    });

    // Tab buttons switching
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const targetTab = e.currentTarget.getAttribute('data-chart');
            
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
            
            e.currentTarget.classList.add('active');
            document.getElementById(`tab-${targetTab}`).classList.add('active');
        });
    });
}

async function updatePrediction() {
    // Read input features
    const requestData = {
        brand: elements.brand.value,
        horsepower: parseFloat(elements.horsepower.value),
        enginesize: parseFloat(elements.enginesize.value),
        curbweight: parseFloat(elements.curbweight.value),
        highwaympg: parseFloat(elements.highwaympg.value),
        carbody: elements.carbody.value,
        fueltype: elements.fueltype.value,
        aspiration: elements.aspiration.value,
        drivewheel: elements.drivewheel.value
    };

    // Update tags
    elements.summaryBody.innerText = elements.carbody.value.charAt(0).toUpperCase() + elements.carbody.value.slice(1);
    elements.summaryFuel.innerText = elements.fueltype.value.charAt(0).toUpperCase() + elements.fueltype.value.slice(1);
    elements.summaryHp.innerText = `${elements.horsepower.value} HP`;

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData)
        });
        
        if (!response.ok) throw new Error('Prediction request failed');
        const result = await response.json();
        currentPrediction = result;
        
        // Update Price Display
        animatePrice(result.prediction);
        
        // Update Brand Comparison Card
        updateComparisonCard(result);
        
        // Update current car point in the scatter plot
        if (scatterChart) {
            const currentXVal = parseFloat(elements[currentXAxis].value);
            scatterChart.data.datasets[1].data = [{ x: currentXVal, y: result.prediction }];
            scatterChart.update();
        }
    } catch (err) {
        console.error('Error fetching prediction:', err);
    }
}

function animatePrice(targetPrice) {
    const duration = 500; // ms
    const startTime = performance.now();
    const startPrice = parseFloat(elements.predictedPrice.innerText.replace(/[^0-9.]/g, '')) || 0;
    
    function update(currentTime) {
        const elapsedTime = currentTime - startTime;
        const progress = Math.min(elapsedTime / duration, 1);
        
        // Easing function (easeOutQuad)
        const ease = progress * (2 - progress);
        const currentVal = startPrice + (targetPrice - startPrice) * ease;
        
        elements.predictedPrice.innerText = new Intl.NumberFormat('en-IN', {
            style: 'currency',
            currency: 'INR',
            maximumFractionDigits: 0
        }).format(currentVal);
        
        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }
    
    requestAnimationFrame(update);
}

function updateComparisonCard(result) {
    const diff = result.difference_percent;
    const brandName = elements.brand.value.charAt(0).toUpperCase() + elements.brand.value.slice(1);
    const formattedAvg = new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
    }).format(result.brand_average);

    elements.priceComparison.className = 'comparison-card';

    if (diff > 0) {
        elements.priceComparison.classList.add('above-avg');
        elements.compArrow.className = 'fa-solid fa-arrow-trend-up';
        elements.compText.innerHTML = `This configuration is <strong>${diff.toFixed(1)}% above</strong> the brand average for <strong>${brandName}</strong> (${formattedAvg}).`;
    } else {
        elements.priceComparison.classList.add('below-avg');
        elements.compArrow.className = 'fa-solid fa-arrow-trend-down';
        elements.compText.innerHTML = `This configuration is <strong>${Math.abs(diff).toFixed(1)}% below</strong> the brand average for <strong>${brandName}</strong> (${formattedAvg}).`;
    }
}

function renderScatterChart() {
    const ctx = document.getElementById('scatter-chart').getContext('2d');
    if (!ctx) return;

    // Get units based on axis name
    const getAxisLabels = (axis) => {
        if (axis === 'enginesize') return 'Engine Size (cid)';
        if (axis === 'horsepower') return 'Horsepower (HP)';
        if (axis === 'curbweight') return 'Curb Weight (lbs)';
        return axis;
    };

    const scatterData = fullDataset.map(car => ({
        x: car[currentXAxis],
        y: car.price,
        brand: car.brand,
        name: car.CarName
    }));

    scatterChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Historical Listings',
                    data: scatterData,
                    backgroundColor: 'rgba(99, 102, 241, 0.35)',
                    borderColor: 'rgba(99, 102, 241, 0.1)',
                    pointRadius: 4,
                    pointHoverRadius: 6
                },
                {
                    label: 'Your Vehicle',
                    data: [], // populated dynamically
                    backgroundColor: '#10b981',
                    borderColor: '#ffffff',
                    pointRadius: 10,
                    pointHoverRadius: 12,
                    borderWidth: 3,
                    boxShadow: '0 0 15px rgba(16, 185, 129, 0.8)'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    labels: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', weight: '600' } }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            if (context.datasetIndex === 0) {
                                const car = context.raw;
                                return `${car.name}: ₹${Math.round(car.y).toLocaleString('en-IN')} (${getAxisLabels(currentXAxis)}: ${car.x})`;
                            } else {
                                return `Your Config: ₹${Math.round(context.raw.y).toLocaleString('en-IN')}`;
                            }
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: getAxisLabels(currentXAxis),
                        color: '#9ca3af',
                        font: { family: 'Outfit', size: 12, weight: '600' }
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af' }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Price (INR)',
                        color: '#9ca3af',
                        font: { family: 'Outfit', size: 12, weight: '600' }
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: {
                        color: '#9ca3af',
                        callback: function(value) { return '₹' + value.toLocaleString('en-IN'); }
                    }
                }
            }
        }
    });
}

function updateScatterChart() {
    if (!scatterChart) return;
    
    const getAxisLabels = (axis) => {
        if (axis === 'enginesize') return 'Engine Size (cid)';
        if (axis === 'horsepower') return 'Horsepower (HP)';
        if (axis === 'curbweight') return 'Curb Weight (lbs)';
        return axis;
    };

    // Update X title and data
    scatterChart.options.scales.x.title.text = getAxisLabels(currentXAxis);
    
    const scatterData = fullDataset.map(car => ({
        x: car[currentXAxis],
        y: car.price,
        brand: car.brand,
        name: car.CarName
    }));
    
    scatterChart.data.datasets[0].data = scatterData;
    
    if (currentPrediction) {
        const currentXVal = parseFloat(elements[currentXAxis].value);
        scatterChart.data.datasets[1].data = [{ x: currentXVal, y: currentPrediction.prediction }];
    }
    
    scatterChart.update();
}

function renderImportanceChart() {
    const ctx = document.getElementById('importance-chart').getContext('2d');
    if (!ctx || !modelMetadata) return;

    const importances = modelMetadata.feature_importances;
    // Format keys for clean display
    const labels = Object.keys(importances).map(label => {
        return label.charAt(0).toUpperCase() + label.slice(1);
    });
    const data = Object.values(importances).map(val => (val * 100).toFixed(1));

    importanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Importance Weight (%)',
                data: data,
                backgroundColor: 'rgba(99, 102, 241, 0.7)',
                borderColor: '#6366f1',
                borderWidth: 1.5,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: {
                        color: '#9ca3af',
                        callback: function(value) { return value + '%'; }
                    }
                }
            }
        }
    });
}
