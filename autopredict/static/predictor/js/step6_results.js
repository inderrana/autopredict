// Step 6: Results and Training Progress
// Handle model training with AJAX and real-time progress updates

let progressInterval;

// Get CSRF token from cookie
function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
        const cookies = document.cookie.split(';');
        for (let i = 0; i < cookies.length; i++) {
            const cookie = cookies[i].trim();
            if (cookie.substring(0, name.length + 1) === (name + '=')) {
                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                break;
            }
        }
    }
    return cookieValue;
}

// Update progress bar
function updateProgress(percent, text) {
    const progressBar = document.getElementById('trainingProgress');
    progressBar.style.width = percent + '%';
    document.getElementById('progressText').textContent = `${percent}% - ${text}`;
    
    // Change color based on progress
    if (percent === 100) {
        progressBar.className = 'progress-bar bg-success';
    } else {
        progressBar.className = 'progress-bar progress-bar-striped progress-bar-animated';
    }
}

// Append log message
function appendLog(message, timestamp) {
    const logDiv = document.getElementById('trainingLog');
    const logEntry = document.createElement('div');
    logEntry.style.marginBottom = '0.5rem';
    logEntry.innerHTML = `<span style="color: #6b7280;">[${timestamp}]</span> ${message}`;
    logDiv.appendChild(logEntry);
    
    // Auto-scroll to bottom
    logDiv.parentElement.scrollTop = logDiv.parentElement.scrollHeight;
}

// Update model status indicator
function updateModelStatus(modelName, statusClass, icon) {
    const modelCards = document.querySelectorAll('.model-card');
    modelCards.forEach(card => {
        if (card.textContent.includes(modelName)) {
            const badge = card.querySelector('.badge');
            if (badge) {
                badge.className = `badge bg-${statusClass}`;
                badge.innerHTML = `<i class="bi bi-${icon}"></i>`;
            }
        }
    });
}

// Poll for training progress
async function pollProgress() {
    try {
        const response = await fetch('/training-progress/');
        const data = await response.json();
        
        if (data.progress > 0) {
            updateProgress(data.progress, 'Training in progress');
            
            // Update log with new messages
            const logDiv = document.getElementById('trainingLog');
            logDiv.innerHTML = '';
            data.logs.forEach(log => {
                appendLog(log.message, log.timestamp);
            });
            
            // If complete, stop polling
            if (data.progress >= 100) {
                clearInterval(progressInterval);
            }
        }
    } catch (error) {
        console.error('Error polling progress:', error);
    }
}

// Train models with AJAX
async function trainModels() {
    console.log('trainModels() called');
    
    // Clear log
    document.getElementById('trainingLog').innerHTML = '<div class="text-muted">Starting...</div>';
    
    // Start polling for progress
    progressInterval = setInterval(pollProgress, 500);  // Poll every 500ms
    
    try {
        console.log('Making POST request to /train-models/');
        const response = await fetch('/train-models/', {
            method: 'POST',
            headers: {
                'X-CSRFToken': getCookie('csrftoken'),
                'Content-Type': 'application/json'
            }
        });
        
        console.log('Response status:', response.status);
        
        if (!response.ok) {
            const errorText = await response.text();
            console.error('Training failed:', errorText);
            throw new Error('Training failed: ' + response.status);
        }
        
        const data = await response.json();
        console.log('Training response:', data);
        console.log('Results:', data.results);
        console.log('Results type:', typeof data.results);
        console.log('Results keys:', data.results ? Object.keys(data.results) : 'null');
        
        // Stop polling
        clearInterval(progressInterval);
        updateProgress(100, 'Complete!');
        
        // Check if we have results
        if (!data.success) {
            throw new Error(data.error || 'Training failed');
        }
        
        // Display results
        const bestModelEl = document.getElementById('bestModel');
        const bestScoreEl = document.getElementById('bestScore');
        
        if (bestModelEl && data.best_model) {
            bestModelEl.textContent = data.best_model;
        }
        if (bestScoreEl && data.best_score !== undefined) {
            bestScoreEl.textContent = data.best_score.toFixed(4);
        }
        
        // Display best parameters if tuning was used
        if (data.best_params && Object.keys(data.best_params).length > 0) {
            const paramsContainer = document.getElementById('bestParamsContainer');
            const paramsContent = document.getElementById('bestParamsContent');
            paramsContainer.style.display = 'block';
            
            let paramsHTML = '';
            for (const [model, params] of Object.entries(data.best_params)) {
                paramsHTML += `
                    <div class="card mb-2">
                        <div class="card-header bg-light">
                            <strong>${model}</strong>
                        </div>
                        <div class="card-body">
                            <code style="display: block; white-space: pre-wrap;">${JSON.stringify(params, null, 2)}</code>
                        </div>
                    </div>
                `;
            }
            paramsContent.innerHTML = paramsHTML;
        }
        
        // Show save model button
        const saveBtn = document.getElementById('saveModelBtn');
        console.log('Save button element:', saveBtn);
        if (saveBtn) {
            saveBtn.style.display = 'block';
            console.log('Save button displayed');
            saveBtn.onclick = async function() {
            console.log('Save button clicked');
            this.disabled = true;
            this.innerHTML = '<i class="bi bi-hourglass"></i> Saving...';
            
            try {
                console.log('Saving model for experiment:', data.experiment_id);
                const response = await fetch(`/save-model/${data.experiment_id}/`, {
                    method: 'POST',
                    headers: {
                        'X-CSRFToken': getCookie('csrftoken')
                    }
                });
                
                console.log('Save response status:', response.status);
                const result = await response.json();
                console.log('Save result:', result);
                
                if (result.success) {
                    this.className = 'btn btn-outline-success btn-lg w-100 mb-4';
                    this.innerHTML = '<i class="bi bi-check-circle"></i> Model Saved!';
                    
                    // Add download dropdown button
                    const downloadDiv = document.createElement('div');
                    downloadDiv.className = 'dropdown mb-4';
                    downloadDiv.innerHTML = `
                        <button class="btn btn-info btn-lg w-100 dropdown-toggle" type="button" id="downloadModelDropdown" data-bs-toggle="dropdown" aria-expanded="false">
                            <i class="bi bi-download"></i> Download Model
                        </button>
                        <ul class="dropdown-menu w-100" aria-labelledby="downloadModelDropdown">
                            <li><a class="dropdown-item" href="/download-model/${data.experiment_id}/?format=pkl">
                                <i class="bi bi-file-earmark-code"></i> Download as .pkl
                            </a></li>
                            <li><a class="dropdown-item" href="/download-model/${data.experiment_id}/?format=pickle">
                                <i class="bi bi-file-earmark-code"></i> Download as .pickle
                            </a></li>
                            <li><a class="dropdown-item" href="/download-model/${data.experiment_id}/?format=joblib">
                                <i class="bi bi-file-earmark-zip"></i> Download as .joblib (compressed)
                            </a></li>
                            <li><a class="dropdown-item" href="/download-model/${data.experiment_id}/?format=json">
                                <i class="bi bi-file-earmark-text"></i> Download metadata (JSON)
                            </a></li>
                        </ul>
                    `;
                    this.parentNode.insertBefore(downloadDiv, this.nextSibling);
                } else {
                    alert('Error: ' + (result.error || 'Unknown error'));
                    this.disabled = false;
                    this.innerHTML = '<i class="bi bi-save"></i> Save Best Model';
                }
            } catch (error) {
                console.error('Save model error:', error);
                alert('Error saving model: ' + error.message);
                this.disabled = false;
                this.innerHTML = '<i class="bi bi-save"></i> Save Best Model';
            }
        };
        } else {
            console.error('Save button element not found!');
        }
        
        // Display results table
        console.log('Populating results table...');
        const resultsTable = document.getElementById('resultsTable');
        if (!resultsTable) {
            console.error('Results table element not found!');
            alert('Error: Results table element not found on page. Check HTML structure.');
            return;
        }
        
        resultsTable.innerHTML = ''; // Clear any existing rows
        
        if (!data.results || Object.keys(data.results).length === 0) {
            console.error('No results data received!');
            const row = document.createElement('tr');
            row.innerHTML = '<td colspan="3" class="text-center text-danger">No results available. Check console logs.</td>';
            resultsTable.appendChild(row);
            document.getElementById('resultsContainer').style.display = 'block';
            return;
        }
        
        console.log('Creating table rows for', Object.keys(data.results).length, 'models');
        for (const [model, score] of Object.entries(data.results)) {
            console.log('Adding row for', model, 'with score', score);
            const row = document.createElement('tr');
            const isBest = model === data.best_model;
            if (isBest) row.className = 'table-success';
            
            const isNumber = typeof score === 'number';
            row.innerHTML = `
                <td><strong>${model}</strong> ${isBest ? '<span class="badge bg-success">Best</span>' : ''}</td>
                <td>${isNumber ? score.toFixed(4) : '<span class="text-danger">' + score + '</span>'}</td>
                <td><span class="badge bg-${isNumber ? 'success' : 'danger'}">${isNumber ? 'Success' : 'Failed'}</span></td>
            `;
            resultsTable.appendChild(row);
            
            updateModelStatus(model, isNumber ? 'success' : 'danger', isNumber ? 'check-circle' : 'x-circle');
        }
        
        console.log('Results table populated successfully');
        
        // FORCE show results container - this is critical!
        const resultsContainer = document.getElementById('resultsContainer');
        console.log('Results container element:', resultsContainer);
        if (resultsContainer) {
            resultsContainer.style.display = 'block';
            console.log('Results container display set to block');
        } else {
            console.error('CRITICAL: Results container not found!');
        }
        
    } catch (error) {
        console.error('CRITICAL ERROR in trainModels:', error);
        console.error('Error stack:', error.stack);
        console.error('CRITICAL ERROR in trainModels:', error);
        console.error('Error stack:', error.stack);
        clearInterval(progressInterval);
        updateProgress(0, 'Training failed: ' + error.message);
        
        // Show error in results container
        const resultsContainer = document.getElementById('resultsContainer');
        if (resultsContainer) {
            resultsContainer.style.display = 'block';
            resultsContainer.innerHTML = `
                <div class="alert alert-danger">
                    <i class="bi bi-exclamation-triangle"></i> 
                    <strong>Training Failed:</strong> ${error.message}
                    <br><small>Check console (F12) for details.</small>
                </div>
            `;
        } else {
            alert('CRITICAL ERROR: ' + error.message + '\n\nCheck browser console for details.');
        }
    }
}

// Initialize when document is ready
document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    initTooltips();
    
    // Check if we should start training
    if (typeof selectedModels !== 'undefined' && selectedModels.length > 0) {
        // Simulate progress while training
        let progress = 10;
        updateProgress(progress, 'Initializing...');
        
        const simulateInterval = setInterval(() => {
            if (progress < 90) {
                progress += 5;
                updateProgress(progress, 'Training models... (' + Math.floor(progress) + '%)');
            }
        }, 500);
        
        // Start training
        trainModels().then(() => {
            clearInterval(simulateInterval);
        });
    }
});
