/**
 * Advanced RAG Chatbot - JavaScript Frontend
 * Handles document upload, chat interactions, and UI updates
 */

const API_BASE_URL = '/api';

// State management
const appState = {
    documents: [],
    conversations: [],
    isLoading: false,
    selectedDocument: null,
};

// DOM Elements
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const uploadProgress = document.getElementById('upload-progress');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const documentsList = document.getElementById('documents-list');
const chatMessages = document.getElementById('chat-messages');
const queryInput = document.getElementById('query-input');
const sendBtn = document.getElementById('send-btn');
const docCount = document.getElementById('doc-count');
const chatCount = document.getElementById('chat-count');
const answerModal = document.getElementById('answer-modal');
const closeModalBtn = document.getElementById('close-modal');

// Event Listeners
setupEventListeners();

function setupEventListeners() {
    // Upload area
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    // File input
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Chat
    queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !appState.isLoading) {
            handleQuery();
        }
    });

    sendBtn.addEventListener('click', handleQuery);

    // Modal
    closeModalBtn.addEventListener('click', closeModal);
    answerModal.addEventListener('click', (e) => {
        if (e.target === answerModal) {
            closeModal();
        }
    });

    // Initial load
    loadDocuments();
    loadChatHistory();
}

/**
 * Handle file selection and upload
 */
async function handleFileSelect(file) {
    // Validate file
    if (!file.name.endsWith('.pdf')) {
        showError('Please select a PDF file');
        return;
    }

    if (file.size > 100 * 1024 * 1024) {
        showError('File size must be less than 100 MB');
        return;
    }

    // Upload file
    uploadProgress.classList.remove('hidden');
    progressFill.style.width = '0%';
    progressText.textContent = 'Uploading...';

    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', file.name.replace('.pdf', ''));

    try {
        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += Math.random() * 30;
            if (progress > 90) progress = 90;
            progressFill.style.width = progress + '%';
        }, 300);

        const response = await fetch(`${API_BASE_URL}/documents/upload/`, {
            method: 'POST',
            body: formData,
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.error?.file?.[0] || data.error || 'Upload failed');
        }

        progressFill.style.width = '100%';
        progressText.textContent = 'Processing complete!';

        await new Promise((resolve) => setTimeout(resolve, 1500));
        uploadProgress.classList.add('hidden');

        // Reset input
        fileInput.value = '';

        // Reload documents
        await loadDocuments();
        updateUIState();

        // Remove welcome message if present
        const welcomeMessage = chatMessages.querySelector('.welcome-message');
        if (welcomeMessage) {
            welcomeMessage.remove();
        }

        // Add a system message in the chat area inviting the user to chat
        const docName = file.name.replace('.pdf', '');
        addSystemMessage(
            `📄 "${docName}" uploaded successfully!`,
            `You can now chat with this document. Ask any questions below — just like ChatGPT! 💬`
        );

        // Focus the input so user can start chatting immediately
        queryInput.focus();
    } catch (error) {
        uploadProgress.classList.add('hidden');
        showError(`Upload failed: ${error.message}`);
        console.error('Upload error:', error);
    }
}

/**
 * Load documents from server
 */
async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE_URL}/documents/list_documents/`);
        const data = await response.json();

        appState.documents = data;
        docCount.textContent = data.length;
        renderDocuments();
        updateUIState();
    } catch (error) {
        console.error('Error loading documents:', error);
        showError('Failed to load documents');
    }
}

/**
 * Render documents list
 */
function renderDocuments() {
    if (appState.documents.length === 0) {
        documentsList.innerHTML = '<div class="empty-state"><p>No documents uploaded yet</p></div>';
        return;
    }

    documentsList.innerHTML = appState.documents
        .map((doc) => `
            <div class="document-item">
                <div class="document-name" title="${doc.name}">${doc.name}</div>
                <div class="document-meta">
                    <span>${doc.chunk_count} chunks</span>
                    <span class="document-status status-${doc.processing_status.toLowerCase()}">
                        ${doc.processing_status}
                    </span>
                </div>
                <div class="document-meta">
                    <span>${doc.page_count} pages</span>
                    <span>${(doc.file_size / 1024 / 1024).toFixed(2)} MB</span>
                </div>
                <button class="document-delete" onclick="deleteDocument('${doc.id}')">Delete</button>
            </div>
        `)
        .join('');
}

/**
 * Delete a document
 */
async function deleteDocument(docId) {
    if (!confirm('Are you sure you want to delete this document?')) {
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/documents/${docId}/delete_document/`, {
            method: 'DELETE',
        });

        if (!response.ok) {
            throw new Error('Failed to delete document');
        }

        await loadDocuments();
        showSuccess('Document deleted successfully');
    } catch (error) {
        console.error('Delete error:', error);
        showError('Failed to delete document');
    }
}

/**
 * Handle chat query
 */
async function handleQuery() {
    const query = queryInput.value.trim();

    if (!query) {
        return;
    }

    if (appState.documents.length === 0) {
        showError('Please upload a document first');
        return;
    }

    // Remove welcome message if present
    const welcomeMessage = chatMessages.querySelector('.welcome-message');
    if (welcomeMessage) {
        welcomeMessage.remove();
    }

    // Add user message to chat
    addChatMessage(query, 'user');
    queryInput.value = '';
    appState.isLoading = true;
    updateUIState();

    // Show loading indicator
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'chat-message assistant-message';
    loadingDiv.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="message-text">
                <span class="loading"></span> Thinking...
            </div>
        </div>
    `;
    chatMessages.appendChild(loadingDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
        const response = await fetch(`${API_BASE_URL}/chat/query/`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                top_k: 5,
                include_metadata: true,
            }),
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.error || 'Query failed');
        }

        const result = await response.json();

        // Remove loading indicator
        loadingDiv.remove();

        // Add assistant message
        addChatMessage(result.answer, 'assistant', result);

        // Update stats
        appState.conversations.push(result);
        chatCount.textContent = appState.conversations.length;
    } catch (error) {
        console.error('Query error:', error);
        loadingDiv.remove();
        addChatMessage(
            `Error: ${error.message}`,
            'assistant',
            null,
            true
        );
    } finally {
        appState.isLoading = false;
        updateUIState();
    }
}

/**
 * Add message to chat
 */
function addChatMessage(text, role, metadata = null, isError = false) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${role}-message`;

    const avatar = role === 'user' ? '👤' : '🤖';
    const avatarClass = role === 'user' ? 'user-message' : 'assistant-message';

    let metadataHTML = '';

    if (metadata && role === 'assistant' && !isError) {
        const metricsHTML = `
            <div class="metadata-row">
                <span class="metadata-label">Retrieval:</span>
                <span>${metadata.metrics.retrieval_time_ms.toFixed(2)}ms</span>
            </div>
            <div class="metadata-row">
                <span class="metadata-label">LLM Response:</span>
                <span>${metadata.metrics.llm_response_time_ms.toFixed(2)}ms</span>
            </div>
            <div class="metadata-row">
                <span class="metadata-label">Total:</span>
                <span>${metadata.metrics.total_time_ms.toFixed(2)}ms</span>
            </div>
        `;

        let sourcesHTML = '';
        if (metadata.sources && metadata.sources.length > 0) {
            sourcesHTML = `
                <div class="sources-list">
                    <span class="sources-title">📚 Sources:</span>
                    ${metadata.sources.map((s) => `<span class="source-item">${s}</span>`).join('')}
                </div>
            `;
        }

        metadataHTML = `
            <div class="message-metadata">
                ${metricsHTML}
                ${sourcesHTML}
                <button class="message-button" onclick="showAnswerDetails('${escapeHtml(text)}', ${JSON.stringify(metadata).replace(/'/g, '&apos;')})">
                    View Details
                </button>
            </div>
        `;
    }

    messageDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            <div class="message-text">${escapeHtml(text)}</div>
            ${metadataHTML}
        </div>
    `;

    if (isError) {
        messageDiv.querySelector('.message-content').style.background = 'rgba(239, 68, 68, 0.1)';
        messageDiv.querySelector('.message-text').style.color = 'var(--danger-color)';
    }

    chatMessages.appendChild(messageDiv);
    // Scroll to bottom smoothly
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Load chat history and render previous messages
 */
async function loadChatHistory() {
    try {
        const response = await fetch(`${API_BASE_URL}/chat/chat_history/`);
        const data = await response.json();

        appState.conversations = data;
        chatCount.textContent = data.length;

        // Render previous chat messages if history exists
        if (data.length > 0) {
            // Remove welcome message
            const welcomeMessage = chatMessages.querySelector('.welcome-message');
            if (welcomeMessage) {
                welcomeMessage.remove();
            }

            // Render messages in chronological order (API returns newest first)
            const chronological = [...data].reverse();
            chronological.forEach(msg => {
                // Add user question
                addChatMessage(msg.query, 'user');

                // Build metadata object matching the format handleQuery produces
                const metadata = {
                    sources: msg.source_documents || [],
                    metrics: {
                        retrieval_time_ms: msg.retrieval_time_ms || 0,
                        llm_response_time_ms: msg.llm_response_time_ms || 0,
                        total_time_ms: msg.total_time_ms || 0,
                    },
                    metadata: {
                        retrieved_chunks: msg.retrieved_chunks || [],
                        query_type: msg.query_type || 'SEMANTIC_QUERY',
                    },
                };

                // Add assistant response
                addChatMessage(msg.response, 'assistant', metadata);
            });

            // Scroll to bottom
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    } catch (error) {
        console.error('Error loading chat history:', error);
    }
}

/**
 * Show answer details in modal
 */
function showAnswerDetails(answer, metadata) {
    const modalAnswer = document.getElementById('modal-answer');

    const detailsHTML = `
        <div style="margin-bottom: 20px;">
            <h3 style="margin-bottom: 10px;">Answer</h3>
            <p style="line-height: 1.6; color: var(--text-primary);">${escapeHtml(answer)}</p>
        </div>

        ${metadata.sources && metadata.sources.length > 0
            ? `
            <div style="margin-bottom: 20px;">
                <h3 style="margin-bottom: 10px;">Sources</h3>
                <ul style="list-style: none; padding: 0;">
                    ${metadata.sources
                .map((s) => `<li style="padding: 4px 0; color: var(--primary-color);">📄 ${escapeHtml(s)}</li>`)
                .join('')}
                </ul>
            </div>
            `
            : ''
        }

        <div>
            <h3 style="margin-bottom: 10px;">Performance Metrics</h3>
            <table style="width: 100%; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid var(--border-color);">
                    <td style="padding: 8px; font-weight: 500;">Metric</td>
                    <td style="padding: 8px; text-align: right; font-weight: 500;">Time (ms)</td>
                </tr>
                <tr style="border-bottom: 1px solid var(--border-color);">
                    <td style="padding: 8px;">Retrieval</td>
                    <td style="padding: 8px; text-align: right;">${metadata.metrics.retrieval_time_ms.toFixed(2)}</td>
                </tr>
                <tr style="border-bottom: 1px solid var(--border-color);">
                    <td style="padding: 8px;">LLM Response</td>
                    <td style="padding: 8px; text-align: right;">${metadata.metrics.llm_response_time_ms.toFixed(2)}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: 500;">Total</td>
                    <td style="padding: 8px; text-align: right; font-weight: 500;">${metadata.metrics.total_time_ms.toFixed(2)}</td>
                </tr>
            </table>
        </div>

        ${metadata.metadata && metadata.metadata.retrieved_chunks
            ? `
            <div style="margin-top: 20px;">
                <h3 style="margin-bottom: 10px;">Retrieved Chunks</h3>
                <div style="background: var(--bg-secondary); padding: 12px; border-radius: 6px; font-size: 13px; color: var(--text-secondary);">
                    <p style="margin: 0;">Count: ${metadata.metadata.retrieved_chunks.length}</p>
                    <p style="margin: 4px 0 0 0;">Type: ${metadata.metadata.query_type}</p>
                </div>
            </div>
            `
            : ''
        }
    `;

    modalAnswer.innerHTML = detailsHTML;
    answerModal.classList.remove('hidden');
}

/**
 * Close modal
 */
function closeModal() {
    answerModal.classList.add('hidden');
}

/**
 * Update UI state based on app state
 */
function updateUIState() {
    const hasDocuments = appState.documents.length > 0;
    const isProcessed = appState.documents.some((d) => d.is_processed);
    const hintEl = document.querySelector('.input-hint');

    // Always keep the input enabled for continuous chatting;
    // only disable while a query is loading
    queryInput.disabled = appState.isLoading;
    sendBtn.disabled = appState.isLoading;

    // Update hint text
    if (hintEl) {
        if (appState.isLoading) {
            hintEl.textContent = 'Processing your question...';
        } else if (!hasDocuments) {
            hintEl.textContent = 'Upload documents first to start asking questions';
        } else {
            hintEl.textContent = 'Ask anything about your uploaded documents';
        }
    }
}

/**
 * Show error message
 */
function showError(message) {
    const notification = createNotification(message, 'error');
    document.body.appendChild(notification);
    setTimeout(() => notification.remove(), 5000);
}

/**
 * Show success message
 */
function showSuccess(message) {
    const notification = createNotification(message, 'success');
    document.body.appendChild(notification);
    setTimeout(() => notification.remove(), 4000);
}

/**
 * Create notification element
 */
function createNotification(message, type) {
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 16px 20px;
        background: ${type === 'error' ? 'var(--danger-color)' : 'var(--secondary-color)'};
        color: white;
        border-radius: 6px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        font-size: 14px;
        z-index: 10000;
        animation: slideInTop 0.3s ease-out;
    `;
    notification.textContent = message;

    const style = document.createElement('style');
    style.textContent = `
        @keyframes slideInTop {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
    `;
    if (!document.querySelector('style[data-notification]')) {
        style.setAttribute('data-notification', '');
        document.head.appendChild(style);
    }

    return notification;
}

/**
 * Escape HTML special characters
 */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Add a styled system message to the chat area (e.g. document uploaded notification)
 */
function addSystemMessage(title, subtitle) {
    const systemDiv = document.createElement('div');
    systemDiv.className = 'chat-message system-message';
    systemDiv.innerHTML = `
        <div class="system-message-content">
            <div class="system-message-title">${escapeHtml(title)}</div>
            <div class="system-message-subtitle">${escapeHtml(subtitle)}</div>
        </div>
    `;
    chatMessages.appendChild(systemDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

/**
 * Start a new chat session — clears the chat area
 */
function startNewChat() {
    // Clear chat messages and show welcome again
    chatMessages.innerHTML = `
        <div class="welcome-message">
            <h2>👋 Welcome to Advanced RAG Chatbot</h2>
            <p>Upload PDF documents and ask questions to get intelligent answers grounded in your documents.</p>
            <div class="feature-list">
                <div class="feature">
                    <span class="feature-icon">🔍</span>
                    <div>
                        <strong>Hybrid Search</strong>
                        <small>Dense embeddings + BM25 sparse search</small>
                    </div>
                </div>
                <div class="feature">
                    <span class="feature-icon">📊</span>
                    <div>
                        <strong>Figure-Aware</strong>
                        <small>Intelligent retrieval of figures and tables</small>
                    </div>
                </div>
                <div class="feature">
                    <span class="feature-icon">✅</span>
                    <div>
                        <strong>Source Citations</strong>
                        <small>Accurate file and page references</small>
                    </div>
                </div>
                <div class="feature">
                    <span class="feature-icon">⚡</span>
                    <div>
                        <strong>Real-time Metrics</strong>
                        <small>Performance monitoring in terminal</small>
                    </div>
                </div>
            </div>
        </div>
    `;
    queryInput.focus();
}

/**
 * Initialize app
 */
console.log('🚀 Advanced RAG Chatbot initialized');
console.log('📊 Features:');
console.log('  ✅ Hybrid Search (Dense + Sparse)');
console.log('  ✅ Figure/Table Aware Retrieval');
console.log('  ✅ Source Citations');
console.log('  ✅ Performance Monitoring');
