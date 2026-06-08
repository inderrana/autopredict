/**
 * Step 4 - Feature Selection
 */

document.addEventListener('DOMContentLoaded', function() {
    const checkboxes = document.querySelectorAll('.feature-checkbox');
    const selectedCount = document.getElementById('selectedCount');
    const selectAllBtn = document.getElementById('selectAll');
    const deselectAllBtn = document.getElementById('deselectAll');
    
    function updateCount() {
        const checked = document.querySelectorAll('.feature-checkbox:checked').length;
        selectedCount.textContent = checked;
    }
    
    checkboxes.forEach(cb => cb.addEventListener('change', updateCount));
    
    selectAllBtn.addEventListener('click', function() {
        checkboxes.forEach(cb => cb.checked = true);
        updateCount();
    });
    
    deselectAllBtn.addEventListener('click', function() {
        checkboxes.forEach(cb => cb.checked = false);
        updateCount();
    });
});
