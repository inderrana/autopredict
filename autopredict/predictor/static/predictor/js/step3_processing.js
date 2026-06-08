/**
 * Step 3 - Processing Options
 */

document.addEventListener('DOMContentLoaded', function() {
    const autoProcessCheckbox = document.getElementById('id_auto_process');
    const customOptions = document.getElementById('customOptions');
    
    function toggleCustomOptions() {
        if (autoProcessCheckbox && autoProcessCheckbox.checked) {
            customOptions.style.display = 'none';
        } else {
            customOptions.style.display = 'block';
        }
    }
    
    if (autoProcessCheckbox) {
        autoProcessCheckbox.addEventListener('change', toggleCustomOptions);
        toggleCustomOptions();
    }
});
