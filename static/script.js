// API Configuration
const API_BASE_URL = 'http://localhost:7000';

// Form submission
document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Show loading state
    document.getElementById('loadingSection').style.display = 'block';
    document.getElementById('errorSection').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'none';
    
    try {
        // Collect form data
        const formData = new FormData(document.getElementById('predictionForm'));
        const data = Object.fromEntries(formData);
        
        // Convert string values to appropriate types
        const input = {
            year_sold: parseInt(data.year_sold),
            month_sold: parseInt(data.month_sold),
            day_sold: parseInt(data.day_sold),
            day_of_week_sold: getDayOfWeek(parseInt(data.year_sold), parseInt(data.month_sold), parseInt(data.day_sold)),
            is_weekend_sold: isWeekend(getDayOfWeek(parseInt(data.year_sold), parseInt(data.month_sold), parseInt(data.day_sold))) ? 1 : 0,
            bedrooms: parseInt(data.bedrooms),
            bathrooms: parseFloat(data.bathrooms),
            sqft_living: parseFloat(data.sqft_living),
            sqft_lot: parseFloat(data.sqft_lot),
            floors: parseInt(data.floors),
            waterfront: data.waterfront ? 1 : 0,
            grade: parseInt(data.grade),
            sqft_basement: parseFloat(data.sqft_basement),
            year_built: parseInt(data.year_built),
            year_renovated: parseInt(data.year_renovated),
            hoa_fee_monthly: parseFloat(data.hoa_fee_monthly),
            dist_to_cbd_miles: parseFloat(data.dist_to_cbd_miles),
            transit_score: parseFloat(data.transit_score),
            school_rating_mean: parseFloat(data.school_rating_mean),
            crime_rate_index: parseFloat(data.crime_rate_index),
            has_basement: parseFloat(data.sqft_basement) > 0 ? 1 : 0,
            is_renovated: parseInt(data.year_renovated) > 0 ? 1 : 0,
            has_hoa: parseFloat(data.hoa_fee_monthly) > 0 ? 1 : 0,
            month_sin: Math.sin(2 * Math.PI * parseInt(data.month_sold) / 12),
            month_cos: Math.cos(2 * Math.PI * parseInt(data.month_sold) / 12),
            dayofweek_sin: Math.sin(2 * Math.PI * getDayOfWeek(parseInt(data.year_sold), parseInt(data.month_sold), parseInt(data.day_sold)) / 7),
            dayofweek_cos: Math.cos(2 * Math.PI * getDayOfWeek(parseInt(data.year_sold), parseInt(data.month_sold), parseInt(data.day_sold)) / 7),
            log_sqft_lot: Math.log1p(parseFloat(data.sqft_lot)),
            log_dist_to_cbd: Math.log1p(parseFloat(data.dist_to_cbd_miles)),
            price_per_sqft: 0, // Will be calculated by backend
            bed_to_bath_ratio: parseInt(data.bedrooms) / (parseFloat(data.bathrooms) + 0.1),
            living_quality_index: parseFloat(data.sqft_living) * parseInt(data.grade),
            accessibility_crime_index: parseFloat(data.dist_to_cbd_miles) * parseFloat(data.crime_rate_index),
            house_age: parseInt(data.year_sold) - parseInt(data.year_built),
            house_age_squared: Math.pow(parseInt(data.year_sold) - parseInt(data.year_built), 2)
        };
        
        // Make API call
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(input)
        });
        
        document.getElementById('loadingSection').style.display = 'none';
        
        if (!response.ok) {
            const error = await response.json();
            showError(`API Error: ${error.detail || 'Unknown error'}`);
            return;
        }
        
        const result = await response.json();
        
        // Display results
        displayResults(result);
        
    } catch (error) {
        document.getElementById('loadingSection').style.display = 'none';
        showError(`Error: ${error.message}`);
    }
});

/**
 * Calculate day of week (0=Monday, 6=Sunday)
 * Using Zeller's congruence algorithm
 */
function getDayOfWeek(year, month, day) {
    if (month < 3) {
        month += 12;
        year -= 1;
    }
    
    const q = day;
    const m = month;
    const k = year % 100;
    const j = Math.floor(year / 100);
    
    const h = (q + Math.floor(13 * (m + 1) / 5) + k + Math.floor(k / 4) + Math.floor(j / 4) - 2 * j) % 7;
    
    // Convert to 0=Monday format
    return (h + 6) % 7;
}

/**
 * Check if day is weekend (5=Saturday, 6=Sunday)
 */
function isWeekend(dayOfWeek) {
    return dayOfWeek === 5 || dayOfWeek === 6;
}

/**
 * Display prediction results
 */
function displayResults(result) {
    const price = result.predicted_price;
    const lower = result.confidence_interval_lower;
    const upper = result.confidence_interval_upper;
    
    document.getElementById('predictedPrice').textContent = formatCurrency(price);
    document.getElementById('confidenceRange').textContent = `${formatCurrency(lower)} - ${formatCurrency(upper)}`;
    
    document.getElementById('resultsSection').style.display = 'flex';
}

/**
 * Show error message
 */
function showError(message) {
    document.getElementById('errorMessage').textContent = message;
    document.getElementById('errorSection').style.display = 'block';
}

/**
 * Format number as currency
 */
function formatCurrency(value) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    }).format(value);
}

// Check API health on page load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) {
            showError('Warning: API server may not be running. Make sure to start the backend with: python -m uvicorn src.api:app --host 0.0.0.0 --port 7000');
        }
    } catch (error) {
        showError(`Connection Error: Cannot reach API at ${API_BASE_URL}. Please ensure the backend is running on port 7000.`);
    }
});
