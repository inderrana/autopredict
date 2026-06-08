/**
 * Step 5 - Model Selection
 */

document.addEventListener('DOMContentLoaded', function() {
    const checkboxes = document.querySelectorAll('.model-checkbox');
    const selectedCount = document.getElementById('selectedCount');
    const selectAllBtn = document.getElementById('selectAll');
    const deselectAllBtn = document.getElementById('deselectAll');
    
    function updateCount() {
        const checked = document.querySelectorAll('.model-checkbox:checked').length;
        selectedCount.textContent = checked;
    }
    
    checkboxes.forEach(cb => cb.addEventListener('change', updateCount));
    
    // Handle model card clicks
    document.querySelectorAll('.model-card').forEach(card => {
        card.addEventListener('click', function(e) {
            if (e.target.type !== 'checkbox') {
                const checkbox = this.querySelector('.model-checkbox');
                checkbox.checked = !checkbox.checked;
                checkbox.dispatchEvent(new Event('change'));
            }
            
            if (this.querySelector('.model-checkbox').checked) {
                this.classList.add('selected');
            } else {
                this.classList.remove('selected');
            }
        });
    });
    
    // Update card styling on checkbox change
    checkboxes.forEach(cb => {
        cb.addEventListener('change', function() {
            const card = this.closest('.model-card');
            if (this.checked) {
                card.classList.add('selected');
            } else {
                card.classList.remove('selected');
            }
            updateCount();
        });
    });
    
    selectAllBtn.addEventListener('click', function() {
        checkboxes.forEach(cb => cb.checked = true);
        document.querySelectorAll('.model-card').forEach(card => card.classList.add('selected'));
        updateCount();
    });
    
    deselectAllBtn.addEventListener('click', function() {
        checkboxes.forEach(cb => cb.checked = false);
        document.querySelectorAll('.model-card').forEach(card => card.classList.remove('selected'));
        updateCount();
    });
    
    // Hyperparameter tuning toggle
    const useTuningCheckbox = document.getElementById('useTuning');
    const tuningOptions = document.getElementById('tuningOptions');
    
    if (useTuningCheckbox) {
        useTuningCheckbox.addEventListener('change', function() {
            if (this.checked) {
                tuningOptions.style.display = 'block';
                tuningOptions.classList.add('animate__animated', 'animate__fadeIn');
            } else {
                tuningOptions.style.display = 'none';
            }
        });
    }
});
