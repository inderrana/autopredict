/**
 * Step 6 - Results and Training
 */

let progressInterval;

function updateProgress(percent, text) {
    const progressBar = document.getElementById('trainingProgress');
    const progressText = document.getElementById('progressText');
    
    if (progressBar && progressText) {
        progressBar.style.width = percent + '%';
        progressText.textContent = `${percent}% - ${text}`;
        
        if (percent === 100) {
            progressBar.className = 'progress-bar bg-success';
        } else {
            progressBar.className = 'progress-bar progress-bar-striped progress-bar-animated';
        }
    }
}

function appendLog(message, timestamp) {
    const logDiv = document.getElementById('trainingLog');
    if (!logDiv) return;
    
    const logEntry = document.createElement('div');
    logEntry.style.marginBottom = '0.5rem';
    logEntry.innerHTML = `<span style="color: #6b7280;">[${timestamp}]</span> ${message}`;
    logDiv.appendChild(logEntry);
    logDiv.parentElement.scrollTop = logDiv.parentElement.scrollHeight;
}

async function pollProgress() {
    try {
        const response = await fetch('/training-progress/');
        const data = await response.json();
        
        if (data.progress > 0) {
            updateProgress(data.progress, 'Training in progress');
            
            const logDiv = document.getElementById('trainingLog');
            if (logDiv) {
                logDiv.innerHTML = '';
                data.logs.forEach(log => {
                    appendLog(log.message, log.timestamp);
                });
            }
            
            if (data.progress >= 100) {
                clearInterval(progressInterval);
            }
        }
    } catch (error) {
        console.error('Error polling progress:', error);
    }
}

async function trainModels() {
    updateProgress(5, 'Preparing data...');
    progressInterval = setInterval(pollProgress, 1000);
    
    try {
        const response = await fetch('/train-models/', {
            method: 'POST',
            headers: {
                'X-CSRFToken': getCookie('csrftoken')
            }
        });
        
        if (!response.ok) {
            throw new Error('Training failed');
        }
        
        const data = await response.json();
        clearInterval(progressInterval);
        updateProgress(100, 'Complete!');
        
        // Display results
        document.getElementById('bestModel').textContent = data.best_model;
        document.getElementById('bestScore').textContent = data.best_score.toFixed(4);
        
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
        saveBtn.style.display = 'block';
        saveBtn.onclick = async function() {
            this.disabled = true;
            this.innerHTML = '<i class="bi bi-hourglass"></i> Saving...';
            
            try {
                const response = await fetch(`/save-model/${data.experiment_id}/`, {
                    method: 'POST',
                    headers: {
                        'X-CSRFToken': getCookie('csrftoken')
                    }
                });
                
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `${data.best_model}_model.pkl`;
                    a.click();
                    this.innerHTML = '<i class="bi bi-check-circle"></i> Downloaded!';
                    this.classList.remove('btn-primary');
                    this.classList.add('btn-success');
                }
            } catch (error) {
                this.innerHTML = '<i class="bi bi-x-circle"></i> Error';
                this.classList.add('btn-danger');
            }
        };
        
        document.getElementById('resultsContainer').style.display = 'block';
        
    } catch (error) {
        clearInterval(progressInterval);
        updateProgress(0, 'Error occurred');
        const logDiv = document.getElementById('trainingLog');
        if (logDiv) {
            logDiv.innerHTML += 
                `<div style="color: #ef4444; margin-top: 1rem;"><strong>Error:</strong> ${error.message}</div>`;
        }
    }
}

// Initialize training if needed
document.addEventListener('DOMContentLoaded', function() {
    const trainingProgress = document.getElementById('trainingProgress');
    if (trainingProgress) {
        trainModels();
    }
});
