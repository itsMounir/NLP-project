import re
from typing import Dict, List, Any

def parse_cv_sections(text: str) -> Dict[str, str]:
    """Parse CV text into sections"""
    if not isinstance(text, str):
        return {}
        
    section_keywords = {
        'Profile': [
            'profile', 'summary', 'objective', 'personal statement',
            'professional summary', 'career objective', 'career summary', 'about me',
            'professional profile'
        ],
        'Experience': [
            'experience', 'work experience', 'employment history',
            'professional experience', 'career history', 'professional background',
            'relevant experience', 'research experience', 'teaching experience',
            'volunteer experience', 'internship experience'
        ],
        'Education': [
            'education', 'academic background', 'qualifications',
            'academic qualifications', 'scholastic record', 'academic history',
            'degrees'
        ],
        'Skills': [
            'skills', 'technical skills', 'professional skills', 'proficiencies',
            'competencies', 'programming languages', 'software', 'technologies',
            'tools', 'platforms', 'technical proficiency', 'environments', 'key skills',
            'core competencies', 'technical expertise'
        ],
        'Projects': [
            'projects', 'personal projects', 'academic projects', 'portfolio',
            'relevant projects', 'key projects', 'side projects'
        ],
        'Languages': [
            'languages', 'language skills', 'linguistic skills', 'language proficiency'
        ],
        'Publications': [
            'publications', 'articles', 'papers', 'conference proceedings',
            'published works', 'research papers'
        ],
        'Certifications': [
            'certifications', 'licenses & certifications', 'professional development',
            'training', 'courses', 'professional certifications', 'licenses'
        ],
        'Awards': [
            'awards', 'honors', 'awards and honors', 'achievements',
            'grants', 'scholarships', 'recognitions', 'distinctions'
        ],
        'Interests': [
            'interests', 'personal interests', 'hobbies', 'extracurriculars',
            'extracurricular activities'
        ],
        'References': [
            'references', 'professional references'
        ],
        'Contact': [
            'contact', 'contact information', 'get in touch'
        ]
    }
    
    all_keywords = [keyword for keywords in section_keywords.values() for keyword in keywords]
    split_pattern = r'\n\s*(' + '|'.join(all_keywords) + r')\s*\n'
    parts = re.split(split_pattern, text, flags=re.IGNORECASE)

    parsed_sections = {}
    for i in range(1, len(parts), 2):
        heading, content = parts[i].strip(), parts[i+1].strip()
        for section_name, keyword_list in section_keywords.items():
            if heading.lower() in keyword_list:
                parsed_sections[section_name] = content
                break
    return parsed_sections

def find_section_positions(text: str, all_aliases: List[str]) -> List[Dict[str, Any]]:
    """Find positions of sections in text"""
    positions = []
    for alias in all_aliases:
        match = re.search(rf'^{alias}:?', text, re.IGNORECASE | re.MULTILINE)
        if match:
            positions.append({'alias': alias, 'pos': match.start()})
    return sorted(positions, key=lambda x: x['pos'])

def extract_section_by_aliases(text: str, target_aliases: List[str], section_positions: List[Dict[str, Any]]) -> str:
    """Extract section content by aliases"""
    start_pos = -1
    section_alias = ""

    for i, section in enumerate(section_positions):
        if section['alias'].lower() in [a.lower() for a in target_aliases]:
            start_pos = section['pos']
            section_alias = section['alias']

            if i + 1 < len(section_positions):
                end_pos = section_positions[i+1]['pos']
            else:
                end_pos = len(text)

            raw_section = text[start_pos:end_pos].strip()
            cleaned_section = re.sub(rf'^{section_alias}:?', '', raw_section, flags=re.IGNORECASE).strip()
            return cleaned_section
    
    return ""

def clean_language_text(language_text: str) -> str:
    """Clean language section text"""
    if not language_text:
        return ""
        
    cleaned_languages = []
    for line in language_text.split('\n'):
        line = line.strip()
        if not line: continue
        if line.startswith('-') or line.startswith('•') or line.startswith('*'): 
            line = line[1:].strip()
        line = re.sub(r'\(.*\)', '', line).strip()
        if line: 
            cleaned_languages.append(line.capitalize())
    
    return ", ".join(cleaned_languages)

def extract_languages_from_text(text: str) -> str:
    """Extract languages from text"""
    # Define common language section aliases
    language_aliases = ['languages', 'language skills', 'linguistic skills', 'language proficiency']
    
    # Find all section positions
    all_heading_aliases = [
        'profile', 'summary', 'objective', 'experience', 'work experience', 'education',
        'skills', 'projects', 'languages', 'publications', 'certifications', 'awards',
        'interests', 'references', 'contact'
    ]
    
    section_positions = find_section_positions(text, all_heading_aliases)
    
    # Extract language section
    language_section = extract_section_by_aliases(text, language_aliases, section_positions)
    
    # Clean and format language text
    return clean_language_text(language_section)