"""
Figure and Table Detection Module
Detects references to figures, tables, and diagrams in text
"""
import re
from typing import List, Tuple, Dict, Any
from .logger import setup_logging, logger

setup_logging()


class FigureTableDetector:
    """Detects and extracts figure and table references from text"""
    
    # Patterns for detecting figure/table references
    PATTERNS = {
        'figure': [
            r'(?:Figure|Fig\.?)\s+(\d+\.\d+|\d+)',  # Figure 3.2 or Fig. 3 or Figure 3
            r'(?:Figure|Fig\.?)\s+(\d+)',             # Figure 1, Fig. 2
        ],
        'table': [
            r'(?:Table|Tbl\.?)\s+(\d+\.\d+|\d+)',     # Table 2.1 or Tbl. 2
            r'(?:Table|Tbl\.?)\s+(\d+)',              # Table 1
        ],
        'diagram': [
            r'(?:Diagram|Diag\.?)\s+(\d+)',           # Diagram 1, Diag. 2
        ],
        'image': [
            r'(?:Image|Img\.?)\s+(\d+)',              # Image 1, Img. 2
        ],
    }
    
    # Query patterns for figure-specific queries
    FIGURE_QUERY_PATTERNS = [
        r'\bfigure\b',
        r'\bfig\b|\bfig\.\b',
        r'\bfigures\b',
        r'\bdiagram\b',
        r'\bdiagrams\b',
        r'\bimage\b',
        r'\bimages\b',
    ]
    
    TABLE_QUERY_PATTERNS = [
        r'\btable\b',
        r'\btbl\b|\btbl\.\b',
        r'\btables\b',
    ]
    
    @classmethod
    def detect_references(cls, text: str) -> Dict[str, List[str]]:
        """
        Detect all figure/table references in text
        
        Args:
            text: The text to analyze
        
        Returns:
            Dictionary with detected references:
            {
                'figures': ['Figure 3.2', 'Fig. 4', ...],
                'tables': ['Table 2.1', ...],
                'diagrams': ['Diagram 1', ...],
                'images': ['Image 2', ...]
            }
        """
        references = {
            'figures': [],
            'tables': [],
            'diagrams': [],
            'images': [],
        }
        
        text_lower = text.lower()
        
        # Detect figures
        for pattern in cls.PATTERNS['figure']:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                ref = match.group(0).strip()
                if ref not in references['figures']:
                    references['figures'].append(ref)
        
        # Detect tables
        for pattern in cls.PATTERNS['table']:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                ref = match.group(0).strip()
                if ref not in references['tables']:
                    references['tables'].append(ref)
        
        # Detect diagrams
        for pattern in cls.PATTERNS['diagram']:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                ref = match.group(0).strip()
                if ref not in references['diagrams']:
                    references['diagrams'].append(ref)
        
        # Detect images
        for pattern in cls.PATTERNS['image']:
            matches = re.finditer(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                ref = match.group(0).strip()
                if ref not in references['images']:
                    references['images'].append(ref)
        
        return references
    
    @classmethod
    def classify_query(cls, query: str) -> Tuple[str, bool, str]:
        """
        Classify a query as semantic, figure, table, or diagram query
        
        Args:
            query: User's query string
        
        Returns:
            Tuple of (query_type, is_special_query, referenced_element)
            - query_type: 'SEMANTIC_QUERY', 'FIGURE_QUERY', 'TABLE_QUERY'
            - is_special_query: Whether this is a special query (requires figure/table context)
            - referenced_element: The specific figure/table being referenced (if any)
        """
        query_lower = query.lower()
        
        # Check for figure references
        if any(re.search(pattern, query_lower) for pattern in cls.FIGURE_QUERY_PATTERNS):
            # Extract specific figure number if mentioned
            fig_pattern = r'(?:figure|fig\.?)\s+(\d+\.\d+|\d+)'
            match = re.search(fig_pattern, query_lower)
            if match:
                fig_num = match.group(1)
                logger.info(f"✨ Query classified as: FIGURE_QUERY (Figure {fig_num})")
                return 'FIGURE_QUERY', True, f"Figure {fig_num}"
            else:
                logger.info(f"✨ Query classified as: FIGURE_QUERY")
                return 'FIGURE_QUERY', True, None
        
        # Check for table references
        if any(re.search(pattern, query_lower) for pattern in cls.TABLE_QUERY_PATTERNS):
            # Extract specific table number if mentioned
            tbl_pattern = r'(?:table|tbl\.?)\s+(\d+\.\d+|\d+)'
            match = re.search(tbl_pattern, query_lower)
            if match:
                tbl_num = match.group(1)
                logger.info(f"✨ Query classified as: TABLE_QUERY (Table {tbl_num})")
                return 'TABLE_QUERY', True, f"Table {tbl_num}"
            else:
                logger.info(f"✨ Query classified as: TABLE_QUERY")
                return 'TABLE_QUERY', True, None
        
        logger.info(f"✨ Query classified as: SEMANTIC_QUERY")
        return 'SEMANTIC_QUERY', False, None
    
    @classmethod
    def extract_figure_numbers(cls, text: str) -> List[str]:
        """Extract all figure numbers from text"""
        figures = []
        fig_pattern = r'(?:Figure|Fig\.?)\s+(\d+\.\d+|\d+)'
        for match in re.finditer(fig_pattern, text, re.IGNORECASE):
            figures.append(match.group(1))
        return figures
    
    @classmethod
    def extract_table_numbers(cls, text: str) -> List[str]:
        """Extract all table numbers from text"""
        tables = []
        tbl_pattern = r'(?:Table|Tbl\.?)\s+(\d+\.\d+|\d+)'
        for match in re.finditer(tbl_pattern, text, re.IGNORECASE):
            tables.append(match.group(1))
        return tables
