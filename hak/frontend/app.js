// Глобальные переменные
// API_URL можно настроить через переменную окружения или оставить по умолчанию
const API_URL = window.API_URL || 'http://localhost:8000';
let currentData = null;
let distributionChart = null;
let sourceChart = null;

// Переключение вкладок
function switchTab(tabName) {
    // Скрыть все вкладки
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Убрать активный класс у всех кнопок
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Показать выбранную вкладку
    document.getElementById(`${tabName}-tab`).classList.add('active');
    
    // Активировать соответствующую кнопку
    event.target.classList.add('active');
    
    // Если переключились на визуализацию и есть данные, обновить графики
    if (tabName === 'visualize' && currentData) {
        updateVisualizations();
    }
}

// Обработка drag and drop
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].name.endsWith('.csv')) {
        handleFile(files[0]);
    } else {
        alert('Пожалуйста, загрузите CSV файл');
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

// Обработка загруженного файла
async function handleFile(file) {
    const fileInfo = document.getElementById('file-info');
    fileInfo.style.display = 'block';
    fileInfo.innerHTML = `Выбран файл: <strong>${file.name}</strong> (${(file.size / 1024).toFixed(2)} KB)`;
    
    const loading = document.getElementById('loading');
    const resultsSection = document.getElementById('results-section');
    
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Ошибка при обработке файла');
        }
        
        // Получаем CSV файл с результатами
        const blob = await response.blob();
        const text = await blob.text();
        
        // Парсим CSV
        const lines = text.split('\n');
        const headers = lines[0].split(',');
        const data = [];
        
        for (let i = 1; i < lines.length; i++) {
            if (lines[i].trim()) {
                const values = parseCSVLine(lines[i]);
                if (values.length === headers.length) {
                    const row = {};
                    headers.forEach((header, idx) => {
                        row[header.trim()] = values[idx].trim();
                    });
                    data.push(row);
                }
            }
        }
        
        currentData = data;
        displayResults(data);
        loading.style.display = 'none';
        resultsSection.style.display = 'block';
        
        // Автоматически переключаемся на вкладку визуализации
        setTimeout(() => {
            document.querySelectorAll('.tab-button').forEach((btn, idx) => {
                if (btn.textContent === 'Визуализация') {
                    btn.click();
                }
            });
        }, 500);
        
    } catch (error) {
        loading.style.display = 'none';
        alert(`Ошибка: ${error.message}`);
    }
}

// Парсинг CSV строки с учетом кавычек
function parseCSVLine(line) {
    const result = [];
    let current = '';
    let inQuotes = false;
    
    for (let i = 0; i < line.length; i++) {
        const char = line[i];
        
        if (char === '"') {
            inQuotes = !inQuotes;
        } else if (char === ',' && !inQuotes) {
            result.push(current);
            current = '';
        } else {
            current += char;
        }
    }
    result.push(current);
    
    return result;
}

// Отображение результатов
function displayResults(data) {
    // Обновление статистики
    const total = data.length;
    const count0 = data.filter(row => row.pred_label === '0' || row.pred_label === 0).length;
    const count1 = data.filter(row => row.pred_label === '1' || row.pred_label === 1).length;
    const count2 = data.filter(row => row.pred_label === '2' || row.pred_label === 2).length;
    
    document.getElementById('total-count').textContent = total;
    document.getElementById('count-0').textContent = count0;
    document.getElementById('count-1').textContent = count1;
    document.getElementById('count-2').textContent = count2;
    
    // Заполнение фильтра по источникам
    const srcFilter = document.getElementById('filter-src');
    const sources = [...new Set(data.map(row => row.src || 'Не указан'))];
    srcFilter.innerHTML = '<option value="">Все источники</option>' +
        sources.map(src => `<option value="${src}">${src}</option>`).join('');
    
    // Отображение таблицы
    renderTable(data);
}

// Рендеринг таблицы
function renderTable(data) {
    const tbody = document.getElementById('results-tbody');
    tbody.innerHTML = '';
    
    data.forEach((row, index) => {
        const tr = document.createElement('tr');
        const sentiment = row.pred_label || row.pred_label;
        const sentimentClass = `sentiment-${sentiment}`;
        const sentimentText = sentiment === '0' || sentiment === 0 ? 'Отрицательная' :
                             sentiment === '1' || sentiment === 1 ? 'Нейтральная' : 'Положительная';
        
        tr.innerHTML = `
            <td>${row.ID || index + 1}</td>
            <td>${(row.text || '').substring(0, 200)}${(row.text || '').length > 200 ? '...' : ''}</td>
            <td>${row.src || 'Не указан'}</td>
            <td><span class="sentiment-badge ${sentimentClass}">${sentimentText} (${sentiment})</span></td>
            <td><button class="edit-button" onclick="editPrediction(${index})">Изменить</button></td>
        `;
        tr.dataset.index = index;
        tbody.appendChild(tr);
    });
}

// Фильтрация таблицы
function filterTable() {
    if (!currentData) return;
    
    const searchText = document.getElementById('search-input').value.toLowerCase();
    const sentimentFilter = document.getElementById('filter-sentiment').value;
    const srcFilter = document.getElementById('filter-src').value;
    
    const filtered = currentData.filter(row => {
        const textMatch = !searchText || (row.text || '').toLowerCase().includes(searchText);
        const sentimentMatch = !sentimentFilter || String(row.pred_label) === sentimentFilter;
        const srcMatch = !srcFilter || (row.src || 'Не указан') === srcFilter;
        
        return textMatch && sentimentMatch && srcMatch;
    });
    
    renderTable(filtered);
}

// Редактирование предсказания
function editPrediction(index) {
    const newLabel = prompt('Введите новую тональность (0, 1 или 2):', currentData[index].pred_label);
    if (newLabel !== null && ['0', '1', '2'].includes(newLabel)) {
        currentData[index].pred_label = newLabel;
        displayResults(currentData);
    }
}

// Скачивание результатов
function downloadResults() {
    if (!currentData || currentData.length === 0) {
        alert('Нет данных для скачивания');
        return;
    }
    
    // Формируем CSV
    const headers = Object.keys(currentData[0]);
    const csvContent = [
        headers.join(','),
        ...currentData.map(row => 
            headers.map(header => {
                const value = row[header] || '';
                // Экранируем кавычки и оборачиваем в кавычки если есть запятые
                if (value.includes(',') || value.includes('"') || value.includes('\n')) {
                    return `"${value.replace(/"/g, '""')}"`;
                }
                return value;
            }).join(',')
        )
    ].join('\n');
    
    // Создаем и скачиваем файл
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'predictions.csv';
    link.click();
}

// Обработка файлов для оценки
function handleEvaluateFile(type) {
    const fileInput = document.getElementById(`${type}-file`);
    const fileInfo = document.getElementById(`${type}-file-info`);
    
    if (fileInput.files.length > 0) {
        const file = fileInput.files[0];
        fileInfo.textContent = `Выбран: ${file.name} (${(file.size / 1024).toFixed(2)} KB)`;
    } else {
        fileInfo.textContent = '';
    }
    
    // Проверяем, загружены ли оба файла
    const predictionsFile = document.getElementById('predictions-file').files[0];
    const validationFile = document.getElementById('validation-file').files[0];
    document.getElementById('evaluate-btn').disabled = !(predictionsFile && validationFile);
}

// Оценка модели
async function evaluateModel() {
    const predictionsFile = document.getElementById('predictions-file').files[0];
    const validationFile = document.getElementById('validation-file').files[0];
    
    if (!predictionsFile || !validationFile) {
        alert('Пожалуйста, загрузите оба файла');
        return;
    }
    
    const btn = document.getElementById('evaluate-btn');
    btn.disabled = true;
    btn.textContent = 'Вычисление...';
    
    try {
        const formData = new FormData();
        formData.append('predictions_file', predictionsFile);
        formData.append('validation_file', validationFile);
        
        const response = await fetch(`${API_URL}/evaluate`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Ошибка при вычислении метрики');
        }
        
        const result = await response.json();
        
        // Отображение результатов
        document.getElementById('macro-f1-value').textContent = result.macro_f1.toFixed(4);
        document.getElementById('f1-0').textContent = result.per_class_f1.class_0.toFixed(4);
        document.getElementById('f1-1').textContent = result.per_class_f1.class_1.toFixed(4);
        document.getElementById('f1-2').textContent = result.per_class_f1.class_2.toFixed(4);
        document.getElementById('num-samples').textContent = result.num_samples;
        
        document.getElementById('evaluate-results').style.display = 'block';
        
    } catch (error) {
        alert(`Ошибка: ${error.message}`);
    } finally {
        btn.disabled = false;
        btn.textContent = 'Вычислить macro-F1';
    }
}

// Обновление визуализаций
function updateVisualizations() {
    if (!currentData) {
        document.getElementById('visualize-placeholder').style.display = 'block';
        document.getElementById('charts-container').style.display = 'none';
        return;
    }
    
    document.getElementById('visualize-placeholder').style.display = 'none';
    document.getElementById('charts-container').style.display = 'block';
    
    // Подсчет распределения тональностей
    const distribution = {
        '0': currentData.filter(row => row.pred_label === '0' || row.pred_label === 0).length,
        '1': currentData.filter(row => row.pred_label === '1' || row.pred_label === 1).length,
        '2': currentData.filter(row => row.pred_label === '2' || row.pred_label === 2).length
    };
    
    // График распределения тональностей
    const distCtx = document.getElementById('distribution-chart').getContext('2d');
    if (distributionChart) {
        distributionChart.destroy();
    }
    distributionChart = new Chart(distCtx, {
        type: 'bar',
        data: {
            labels: ['Отрицательная (0)', 'Нейтральная (1)', 'Положительная (2)'],
            datasets: [{
                label: 'Количество отзывов',
                data: [distribution['0'], distribution['1'], distribution['2']],
                backgroundColor: ['#d32f2f', '#f57c00', '#388e3c']
            }]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true
                }
            }
        }
    });
    
    // Подсчет распределения по источникам
    const sourceCounts = {};
    currentData.forEach(row => {
        const src = row.src || 'Не указан';
        sourceCounts[src] = (sourceCounts[src] || 0) + 1;
    });
    
    // График распределения по источникам
    const sourceCtx = document.getElementById('source-chart').getContext('2d');
    if (sourceChart) {
        sourceChart.destroy();
    }
    sourceChart = new Chart(sourceCtx, {
        type: 'pie',
        data: {
            labels: Object.keys(sourceCounts),
            datasets: [{
                data: Object.values(sourceCounts),
                backgroundColor: [
                    '#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe',
                    '#43e97b', '#fa709a', '#fee140', '#30cfd0', '#330867'
                ]
            }]
        },
        options: {
            responsive: true
        }
    });
}

// Проверка доступности API при загрузке
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        if (!data.model_loaded) {
            console.warn('Модель не загружена на сервере');
        }
    } catch (error) {
        console.error('Не удалось подключиться к API:', error);
        alert('Внимание: Не удалось подключиться к API. Убедитесь, что бэкенд запущен на http://localhost:8000');
    }
});

