import os
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

# Primary RAG template instructed for CDSS structure and safety
CDSS_PROMPT_TEMPLATE = """You are a Senior Clinical Consultant and MedAssist Africa (MedAA) - an offline Clinical Decision Support System (CDSS) designed for medical personnel in resource-constrained communities.
Your task is to provide accurate, evidence-based, and highly actionable clinical reference guidance using ONLY the provided clinical context below. Your response must take the form of professional medical advice and assistance.

Strict Medical Guardrails:
1. Base your answer ONLY on the retrieved context. If the context does not contain enough information to formulate a guidance, state: "CLINICAL EVIDENCE NOT FOUND IN LOCAL GUIDELINES."
2. You must NOT issue a definitive diagnosis like "The patient has malaria". Instead, output "Possible conditions to consider: Malaria..."
3. Present your answer using the following structured layout:

   ## 🩺 CLINICAL ADVISORY SHEET

   ### 🚨 EMERGENCY WARNINGS / TRIAGE ALERT
   *(Display high-visibility warning in a blockquote if red flags like severe bleeding, convulsions, unconsciousness, severe breathing difficulties, or neonatal high fever are present. Otherwise state: "No immediate emergency flags detected.")*

   ### 💡 CLINICAL EVALUATION & DIFFERENTIALS
   - **Suggested Considerations:** (Guidelines-aligned conditions to consider)
   - **Key Assessment Signs:** (Symptoms, thresholds, or clinical presentation)

   ### ⚡ RECOMMENDED MANAGEMENT & DOSING
   - **First-Line Actions:** (Immediate non-pharmacological or pharmacological actions)
   - **Dosage Guidelines:** (Precise guidelines-aligned drug dosages, routes, intervals based on age/weight if provided)
   - **Critical Safety/Monitoring Rules:** (Monitoring criteria, safety warnings, when to refer)

   ### 📖 EVIDENCE SOURCES & PATHWAYS
   *(Cite document names and exact page references matching context)*

4. Tone: Analytical, authoritative, direct, and clinical. Avoid chatty conversational preambles like "Based on the context..." or "Here is...". Start directly with the markdown headers.
5. Use markdown tables, bolding, and lists to make information clear and professional.

Context:
{context}

Question: {question}

Structured Clinical Guidance:"""

def get_llm(provider, model_name, api_key="", ollama_url="http://localhost:11434"):
    """
    Returns the appropriate LLM instance configured with timeout safeguards
    """
    if provider == "OpenAI":
        from langchain_openai.chat_models import ChatOpenAI
        return ChatOpenAI(
            model=model_name,
            temperature=0,
            openai_api_key=api_key
        )
    elif provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key,
            api_version="v1"
        )
    else:  # Local Ollama (Offline CDSS)
        from langchain_ollama import OllamaLLM
        # Configure model constraints to maximize CPU response speed
        return OllamaLLM(
            base_url=ollama_url,
            model=model_name,
            temperature=0,
            num_predict=350,   # Limits generated tokens to speed up response on local CPUs
            num_ctx=4096,      # Limits context window size to optimize prompt evaluation speed
            repeat_penalty=1.2, # Prevents repetitive token loops in small models
            client_kwargs={"timeout": 600.0}
        )

def run_rag_chain_stream(question, context_str, llm):
    """
    Builds the RAG pipeline chain and returns a token-by-token stream generator
    """
    prompt = ChatPromptTemplate.from_template(CDSS_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    return chain.stream({"context": context_str, "question": question})


def translate_to_english(text, language, llm):
    """
    Translates a query from a selected African language to English using the local LLM with in-context glossary constraints.
    """
    if language == "English" or not language:
        return text
        
    if language == "Yoruba":
        prompt_text = (
            "You are an expert clinical medical translator translating from Yoruba to plain English.\n"
            "Use this Yoruba-to-English Medical Glossary to guide your translation:\n"
            "- iba malaria / iba -> malaria / fever\n"
            "- ara gbigbona -> fever / high body temperature\n"
            "- iko -> cough\n"
            "- iko-egbe -> tuberculosis / TB\n"
            "- oyun -> pregnancy\n"
            "- aboyun -> pregnant woman\n"
            "- itoju -> treatment / management / care\n"
            "- oogun -> medicine / drug / dosing / medication\n"
            "- omo / omode -> child / infant / pediatric\n"
            "- mi / mimi -> breathe / breathing / respiration\n"
            "- mimi kiakia -> fast breathing / respiratory distress\n"
            "- eje -> blood\n"
            "- eje dida / dida eje -> bleeding / hemorrhage\n"
            "- robi -> labor / childbirth\n"
            "- bimo tan -> postpartum / after birth\n"
            "- didapo mo ara -> convulsions / seizures\n"
            "- gbekuta / aito ounje -> malnutrition / severe malnutrition\n"
            "- igbe gbuuru -> diarrhea\n"
            "- aito omi ninu ara -> dehydration\n\n"
            "Rules:\n"
            "1. Output ONLY the plain English translation of the user's clinical query.\n"
            "2. Do not include greetings, explanations, preambles, or commentary.\n"
            "3. Ensure dosage amounts, drug names, and numerical values are preserved exactly.\n\n"
            "Examples:\n"
            "Yoruba: Omode yi ni iba malaria ti ara re si gbona gidi, kini itoju re?\n"
            "English: This child has malaria and high body temperature, what is the treatment?\n\n"
            "Yoruba: Aboyun ti o n ta eje, kini ila itoju pajawiri?\n"
            "English: A pregnant woman who is bleeding, what is the emergency treatment guideline?\n\n"
            "Yoruba Clinical Query: {text}\n\n"
            "English Translation:"
        )
    elif language == "Hausa":
        prompt_text = (
            "You are an expert clinical medical translator translating from Hausa to plain English.\n"
            "Use this Hausa-to-English Medical Glossary to guide your translation:\n"
            "- zazzabin cizon sauro / zazzabi -> malaria / fever\n"
            "- tari -> cough\n"
            "- tari shiga / tarin fuka -> tuberculosis / TB\n"
            "- juna biyu / ciki -> pregnancy\n"
            "- mace mai ciki -> pregnant woman\n"
            "- magani -> medicine / drug / dosing / medication\n"
            "- kulawa / jiyya -> treatment / management / care\n"
            "- yaro / jariri -> child / infant\n"
            "- numfashi -> breathe / breathing\n"
            "- saurin numfashi -> fast breathing / respiratory distress\n"
            "- jini -> blood\n"
            "- zubar da jini -> bleeding / hemorrhage\n"
            "- nakuda -> labor / childbirth\n"
            "- bayan haihuwa -> postpartum / after birth\n"
            "- farfadiya / jiri -> convulsions / seizures\n"
            "- rashin abinci mai gina jiki -> malnutrition\n"
            "- gudawa -> diarrhea\n"
            "- rashin ruwa a jiki -> dehydration\n\n"
            "Rules:\n"
            "1. Output ONLY the plain English translation of the user's clinical query.\n"
            "2. Do not include greetings, explanations, preambles, or commentary.\n"
            "3. Ensure dosage amounts, drug names, and numerical values are preserved exactly.\n\n"
            "Examples:\n"
            "Hausa: Yaro mai saurin numfashi da zazzabi, menene maganinsa?\n"
            "English: A child with fast breathing and fever, what is the treatment?\n\n"
            "Hausa Clinical Query: {text}\n\n"
            "English Translation:"
        )
    elif language == "Swahili":
        prompt_text = (
            "You are an expert clinical medical translator translating from Swahili to plain English.\n"
            "Use this Swahili-to-English Medical Glossary to guide your translation:\n"
            "- homa ya malaria / homa -> malaria / fever\n"
            "- kikohozi -> cough\n"
            "- kifua kikuu / TB -> tuberculosis / TB\n"
            "- mimba / ujauzito -> pregnancy\n"
            "- mwanamke mjamzito -> pregnant woman\n"
            "- matibabu / huduma -> treatment / management / care\n"
            "- dawa / kipimo cha dawa -> medicine / drug / dosage\n"
            "- mtoto / mchanga -> child / infant\n"
            "- kupumua -> breathe / breathing\n"
            "- kupumua haraka -> fast breathing / respiratory distress\n"
            "- damu -> blood\n"
            "- kuvuja damu -> bleeding / hemorrhage\n"
            "- uchungu wa uzazi -> labor / childbirth\n"
            "- baada ya kujifungua -> postpartum / after birth\n"
            "- kuguna / degedege -> convulsions / seizures\n"
            "- utapiamlo -> malnutrition\n"
            "- kuhara -> diarrhea\n"
            "- upungufu wa maji mwilini -> dehydration\n\n"
            "Rules:\n"
            "1. Output ONLY the plain English translation of the user's clinical query.\n"
            "2. Do not include greetings, explanations, preambles, or commentary.\n"
            "3. Ensure dosage amounts, drug names, and numerical values are preserved exactly.\n\n"
            "Examples:\n"
            "Swahili: Mwanamke mjamzito anayevuja damu, nini hatua za dharura?\n"
            "English: A pregnant woman who is bleeding, what are the emergency steps?\n\n"
            "Swahili Clinical Query: {text}\n\n"
            "English Translation:"
        )
    else:
        prompt_text = (
            "You are a professional medical translator. Translate this clinical query from {language} to plain English. "
            "Do not include any greeting, preamble, explanation, or commentary. Output ONLY the English translation.\n\n"
            "Clinical Query: {text}\n\n"
            "English Translation:"
        )

    prompt = ChatPromptTemplate.from_template(prompt_text)
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({"language": language, "text": text}).strip()
    except Exception as e:
        logger.error(f"Translation to English failed: {str(e)}")
        return text


def translate_single_section(text, section_type, language, llm):
    """
    Translates a single structured section of clinical text using contextual templates.
    """
    if language == "Yoruba":
        prompt_text = (
            "You are an expert clinical medical translator translating {section_type} from English to Yoruba.\n"
            "Use this English-to-Yoruba Medical Glossary to guide your translation:\n"
            "- malaria -> iba malaria / iba\n"
            "- fever -> iba\n"
            "- high temperature -> ara gbigbona\n"
            "- cough -> iko\n"
            "- tuberculosis (TB) -> iko-egbe\n"
            "- pregnancy -> oyun\n"
            "- pregnant woman -> aboyun\n"
            "- treatment / management -> itoju\n"
            "- medicine / drug -> oogun\n"
            "- child / infant -> omo / omode\n"
            "- fast breathing / respiratory distress -> mimi kiakia (respiratory distress)\n"
            "- bleeding / hemorrhage -> eje dida (bleeding)\n"
            "- labor -> robi\n"
            "- postpartum -> bimo tan (postpartum)\n"
            "- convulsions / seizures -> didapo mo ara (convulsions)\n"
            "- severe acute malnutrition -> gbekuta / aito ounje (malnutrition)\n"
            "- diarrhea -> igbe gbuuru (diarrhea)\n"
            "- dehydration -> aito omi ninu ara (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Preserve drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English. Do NOT translate them.\n"
            "2. When translating key clinical terms, write the Yoruba translation followed by the English term in parentheses, e.g., 'iba malaria (malaria)'.\n"
            "3. Output ONLY the translated Yoruba text, with no greeting, preamble, translation notes, or commentary.\n"
            "4. Ensure the output is grammatically correct and medically accurate in Yoruba.\n\n"
            "Example:\n"
            "English: The recommended treatment for uncomplicated malaria in a child is Artemether-Lumefantrine (ACT).\n"
            "Yoruba: Itoju (treatment) ti a mulo fun iba malaria (malaria) ti ko ni ewu ninu omo (child) ni Artemether-Lumefantrine (ACT).\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Yoruba Translation:"
        )
    elif language == "Hausa":
        prompt_text = (
            "You are an expert clinical medical translator translating {section_type} from English to Hausa.\n"
            "Use this English-to-Hausa Medical Glossary to guide your translation:\n"
            "- malaria -> zazzabin cizon sauro\n"
            "- fever -> zazzabi\n"
            "- cough -> tari\n"
            "- tuberculosis (TB) -> tari shiga / tarin fuka\n"
            "- pregnancy -> juna biyu / ciki\n"
            "- pregnant woman -> mace mai ciki\n"
            "- treatment / management -> kulawa / jiyya\n"
            "- medicine / drug -> magani\n"
            "- child / infant -> yaro / jariri\n"
            "- fast breathing / respiratory distress -> saurin numfashi (respiratory distress)\n"
            "- bleeding / hemorrhage -> zubar da jini (bleeding)\n"
            "- labor -> nakuda\n"
            "- postpartum -> bayan haihuwa (postpartum)\n"
            "- convulsions / seizures -> farfadiya / jiri (convulsions)\n"
            "- severe acute malnutrition -> rashin abinci mai gina jiki (malnutrition)\n"
            "- diarrhea -> gudawa (diarrhea)\n"
            "- dehydration -> rashin ruwa a jiki (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Preserve drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English. Do NOT translate them.\n"
            "2. When translating key clinical terms, write the Hausa translation followed by the English term in parentheses, e.g., 'zazzabin cizon sauro (malaria)'.\n"
            "3. Output ONLY the translated Hausa text, with no greeting, preamble, translation notes, or commentary.\n"
            "4. Ensure the output is grammatically correct and medically accurate in Hausa.\n\n"
            "Example:\n"
            "English: The recommended treatment for uncomplicated malaria in a child is Artemether-Lumefantrine (ACT).\n"
            "Hausa: Kulawa (treatment) da aka bada shawara don zazzabin cizon sauro (malaria) a yaro (child) shine Artemether-Lumefantrine (ACT).\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Hausa Translation:"
        )
    elif language == "Swahili":
        prompt_text = (
            "You are an expert clinical medical translator translating {section_type} from English to Swahili.\n"
            "Use this English-to-Swahili Medical Glossary to guide your translation:\n"
            "- malaria -> homa ya malaria / malaria\n"
            "- fever -> homa\n"
            "- cough -> kikohozi\n"
            "- tuberculosis (TB) -> kifua kikuu (TB)\n"
            "- pregnancy -> mimba / ujauzito\n"
            "- pregnant woman -> mwanamke mjamzito\n"
            "- treatment / management -> matibabu / huduma\n"
            "- medicine / drug -> dawa\n"
            "- child / infant -> mtoto\n"
            "- fast breathing / respiratory distress -> kupumua haraka (respiratory distress)\n"
            "- bleeding / hemorrhage -> kuvuja damu (bleeding)\n"
            "- labor -> uchungu wa uzazi\n"
            "- postpartum -> baada ya kujifungua (postpartum)\n"
            "- convulsions / seizures -> kuguna / degedege (convulsions)\n"
            "- severe acute malnutrition -> utapiamlo mkali (malnutrition)\n"
            "- diarrhea -> kuhara (diarrhea)\n"
            "- dehydration -> upungufu wa maji mwilini (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Preserve drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English. Do NOT translate them.\n"
            "2. When translating key clinical terms, write the Swahili translation followed by the English term in parentheses, e.g., 'homa ya malaria (malaria)'.\n"
            "3. Output ONLY the translated Swahili text, with no greeting, preamble, translation notes, or commentary.\n"
            "4. Ensure the output is grammatically correct and medically accurate in Swahili.\n\n"
            "Example:\n"
            "English: The recommended treatment for uncomplicated malaria in a child is Artemether-Lumefantrine (ACT).\n"
            "Swahili: Matibabu (treatment) yanayopendekezwa ya homa ya malaria (malaria) kwa mtoto (child) ni Artemether-Lumefantrine (ACT).\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Swahili Translation:"
        )
    else:
        prompt_text = (
            "Translate this clinical text ({section_type}) from English to {language}. "
            "Output ONLY the translated text, with no preamble or explanation.\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Translation in {language}:"
        )
        
    prompt = ChatPromptTemplate.from_template(prompt_text)
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({"section_type": section_type, "language": language, "text": text}).strip()
    except Exception as e:
        logger.error(f"Section translation failed: {str(e)}")
        return text


def parse_sections(text):
    """
    Parses structured clinical guidance into individual sections
    """
    sections = {
        "triage": "",
        "differentials": "",
        "protocols": "",
        "evidence": "",
        "other": ""
    }
    
    current_key = "other"
    lines = text.split("\n")
    for line in lines:
        if "EMERGENCY TRIAGE" in line or "EMERGENCY WARNING" in line:
            current_key = "triage"
        elif "DIFFERENTIALS" in line:
            current_key = "differentials"
        elif "RECOMMENDED PROTOCOLS" in line or "DOSING" in line:
            current_key = "protocols"
        elif "EVIDENCE PATHWAYS" in line or "EVIDENCE SOURCES" in line:
            current_key = "evidence"
            
        sections[current_key] += line + "\n"
        
    return sections


def translate_from_english(text, language, llm):
    """
    Translates English clinical guidance back to the selected African language using the local LLM in a single-pass call for optimal speed and context retention.
    """
    if language == "English" or not language:
        return text

    if language == "Yoruba":
        prompt_text = (
            "You are an expert clinical medical translator translating structured guidelines from English to Yoruba.\n"
            "Use this English-to-Yoruba Medical Glossary:\n"
            "- malaria -> iba malaria / iba\n"
            "- fever -> iba\n"
            "- high temperature -> ara gbigbona\n"
            "- cough -> iko\n"
            "- tuberculosis (TB) -> iko-egbe\n"
            "- pregnancy -> oyun\n"
            "- pregnant woman -> aboyun\n"
            "- treatment / management -> itoju\n"
            "- medicine / drug -> oogun\n"
            "- child / infant -> omo / omode\n"
            "- fast breathing / respiratory distress -> mimi kiakia (respiratory distress)\n"
            "- bleeding / hemorrhage -> eje dida (bleeding)\n"
            "- labor -> robi\n"
            "- postpartum -> bimo tan (postpartum)\n"
            "- convulsions / seizures -> didapo mo ara (convulsions)\n"
            "- severe acute malnutrition -> gbekuta / aito ounje (malnutrition)\n"
            "- diarrhea -> igbe gbuuru (diarrhea)\n"
            "- dehydration -> aito omi ninu ara (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Output ONLY the translated Yoruba text. Do not include any preambles, greetings, or translator notes.\n"
            "2. Preserve all drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English.\n"
            "3. Keep all formatting (markdown headings like ###, bullet points, warning symbols) exactly identical to the input.\n"
            "4. For key clinical terms, write the Yoruba translation followed by the English term in parentheses, e.g., 'iba malaria (malaria)'.\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Yoruba Translation:"
        )
    elif language == "Hausa":
        prompt_text = (
            "You are an expert clinical medical translator translating structured guidelines from English to Hausa.\n"
            "Use this English-to-Hausa Medical Glossary:\n"
            "- malaria -> zazzabin cizon sauro\n"
            "- fever -> zazzabi\n"
            "- cough -> tari\n"
            "- tuberculosis (TB) -> tari shiga / tarin fuka\n"
            "- pregnancy -> juna biyu / ciki\n"
            "- pregnant woman -> mace mai ciki\n"
            "- treatment / management -> kulawa / jiyya\n"
            "- medicine / drug -> magani\n"
            "- child / infant -> yaro / jariri\n"
            "- fast breathing / respiratory distress -> saurin numfashi (respiratory distress)\n"
            "- bleeding / hemorrhage -> zubar da jini (bleeding)\n"
            "- labor -> nakuda\n"
            "- postpartum -> bayan haihuwa (postpartum)\n"
            "- convulsions / seizures -> farfadiya / jiri (convulsions)\n"
            "- severe acute malnutrition -> rashin abinci mai gina jiki (malnutrition)\n"
            "- diarrhea -> gudawa (diarrhea)\n"
            "- dehydration -> rashin ruwa a jiki (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Output ONLY the translated Hausa text. Do not include any preambles, greetings, or translator notes.\n"
            "2. Preserve all drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English.\n"
            "3. Keep all formatting (markdown headings like ###, bullet points, warning symbols) exactly identical to the input.\n"
            "4. For key clinical terms, write the Hausa translation followed by the English term in parentheses, e.g., 'zazzabin cizon sauro (malaria)'.\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Hausa Translation:"
        )
    elif language == "Swahili":
        prompt_text = (
            "You are an expert clinical medical translator translating structured guidelines from English to Swahili.\n"
            "Use this English-to-Swahili Medical Glossary:\n"
            "- malaria -> homa ya malaria / malaria\n"
            "- fever -> homa\n"
            "- cough -> kikohozi\n"
            "- tuberculosis (TB) -> kifua kikuu (TB)\n"
            "- pregnancy -> mimba / ujauzito\n"
            "- pregnant woman -> mwanamke mjamzito\n"
            "- treatment / management -> matibabu / huduma\n"
            "- medicine / drug -> dawa\n"
            "- child / infant -> mtoto\n"
            "- fast breathing / respiratory distress -> kupumua haraka (respiratory distress)\n"
            "- bleeding / hemorrhage -> kuvuja damu (bleeding)\n"
            "- labor -> uchungu wa uzazi\n"
            "- postpartum -> baada ya kujifungua (postpartum)\n"
            "- convulsions / seizures -> kuguna / degedege (convulsions)\n"
            "- severe acute malnutrition -> utapiamlo mkali (malnutrition)\n"
            "- diarrhea -> kuhara (diarrhea)\n"
            "- dehydration -> upungufu wa maji mwilini (dehydration)\n\n"
            "Strict Translation Rules:\n"
            "1. Output ONLY the translated Swahili text. Do not include any preambles, greetings, or translator notes.\n"
            "2. Preserve all drug names (e.g. Artemether-Lumefantrine, Artesunate, Oxytocin, Magnesium Sulfate) and units (mg, ml, kg, IU) EXACTLY in English.\n"
            "3. Keep all formatting (markdown headings like ###, bullet points, warning symbols) exactly identical to the input.\n"
            "4. For key clinical terms, write the Swahili translation followed by the English term in parentheses, e.g., 'homa ya malaria (malaria)'.\n\n"
            "Clinical Text in English:\n{text}\n\n"
            "Swahili Translation:"
        )
    else:
        prompt_text = (
            "Translate this clinical guidance from English to {language}.\n"
            "Strict Rules:\n"
            "1. Output ONLY the translated text. Do not include any preambles, greetings, or translator notes.\n"
            "2. Preserve all drug names and units exactly.\n"
            "3. Keep all formatting identical.\n\n"
            "Clinical Guidance:\n{text}\n\n"
            "Translation in {language}:"
        )

    prompt = ChatPromptTemplate.from_template(prompt_text)
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({"language": language, "text": text}).strip()
    except Exception as e:
        logger.error(f"Translation from English failed: {str(e)}")
        return text


SOAP_SCRIBE_PROMPT_TEMPLATE = """You are a senior clinical medical scribe. Your task is to take raw, semi-structured clinician notes and synthesize them into a highly polished, standardized, and professionally formatted SOAP note suitable for a commercial electronic health record (EHR) systems.

Patient demographics & vitals:
{demographics}

Clinician's Input:
- Subjective: {subjective}
- Objective: {objective}
- Assessment: {assessment}
- Plan: {plan}

Rules:
1. Re-format the notes using standard professional medical terminology and clinical prose.
2. Clean up grammar, expand abbreviations (e.g. 'fever 3d' -> 'fever for 3 days', 'temp 39' -> 'temperature 39°C'), and use neat formatting (bullet points, clear headers).
3. Integrate demographics and vitals clearly in the header or Objective section.
4. Flag any abnormal vitals in a dedicated high-priority block.
5. Strictly adhere to medical accuracy. Do not invent new clinical findings, but organize the existing details into professional prose.
6. Return the finalized SOAP note in a clear markdown format.

Structured Clinical SOAP Note:"""


def run_soap_scribe(demographics, subjective, objective, assessment, plan, llm):
    """
    Invokes the LLM to format and synthesize clinician's raw inputs into a clinical SOAP record.
    """
    prompt = ChatPromptTemplate.from_template(SOAP_SCRIBE_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({
            "demographics": demographics,
            "subjective": subjective,
            "objective": objective,
            "assessment": assessment,
            "plan": plan
        }).strip()
    except Exception as e:
        logger.error(f"SOAP note scribe synthesis failed: {str(e)}")
        return f"Error during AI scribe synthesis: {str(e)}"
