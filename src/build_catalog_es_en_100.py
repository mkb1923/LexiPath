"""Curate and verify the 100-word, 6-topic EN->ES catalog against slam_es_en_500 TRAIN."""
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data/prepared/slam_es_en_500/train_exercises.jsonl'
OUT_DIR = ROOT / 'data/v2'
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / 'catalog_es_en_100.json'

TOPICS = [
    {
        'id': 'animals',
        'title': 'Animals',
        'description': 'Learn 18 everyday animal names from pets to wildlife.',
    },
    {
        'id': 'food',
        'title': 'Food & Drinks',
        'description': 'Master 18 essential foods, fruits, and beverages.',
    },
    {
        'id': 'home',
        'title': 'Home & Kitchen',
        'description': 'Practice 16 household rooms, furniture, and tableware words.',
    },
    {
        'id': 'clothing',
        'title': 'Clothing & Style',
        'description': 'Build confidence with 16 everyday clothes and accessories.',
    },
    {
        'id': 'people',
        'title': 'People & Roles',
        'description': 'Identify 16 family members and everyday professions.',
    },
    {
        'id': 'travel_objects',
        'title': 'City, Travel & Objects',
        'description': 'Navigate 16 everyday objects, places, and vehicles.',
    },
]

# (word_key, article, english, example_es, example_en, topic_id)
RAW_WORDS = [
    # 1. Animals (18)
    ('gato', 'el', 'cat', 'El gato duerme en la cama.', 'The cat sleeps on the bed.', 'animals'),
    ('perro', 'el', 'dog', 'Su perro es negro.', 'His dog is black.', 'animals'),
    ('oso', 'el', 'bear', 'El oso camina despacio.', 'The bear walks slowly.', 'animals'),
    ('mono', 'el', 'monkey', 'El mono come fruta.', 'The monkey eats fruit.', 'animals'),
    ('ratón', 'el', 'mouse', 'El ratón bebe leche.', 'The mouse drinks milk.', 'animals'),
    ('caballo', 'el', 'horse', 'El caballo corre rápido.', 'The horse runs fast.', 'animals'),
    ('pollo', 'el', 'chicken', 'El pollo está en la granja.', 'The chicken is on the farm.', 'animals'),
    ('pescado', 'el', 'fish', 'Nuestro gato come pescado.', 'Our cat eats fish.', 'animals'),
    ('pato', 'el', 'duck', 'El pato bebe agua.', 'The duck drinks water.', 'animals'),
    ('toro', 'el', 'bull', 'El toro come en el campo.', 'The bull eats in the field.', 'animals'),
    ('león', 'el', 'lion', 'El león es un animal fuerte.', 'The lion is a strong animal.', 'animals'),
    ('pingüino', 'el', 'penguin', 'El pingüino vive en el frío.', 'The penguin lives in the cold.', 'animals'),
    ('tortuga', 'la', 'turtle', 'La tortuga bebe agua.', 'The turtle drinks water.', 'animals'),
    ('cerdo', 'el', 'pig', 'Un cerdo pequeño.', 'A small pig.', 'animals'),
    ('conejo', 'el', 'rabbit', 'El conejo es blanco.', 'The rabbit is white.', 'animals'),
    ('pájaro', 'el', 'bird', 'El pájaro canta hoy.', 'The bird sings today.', 'animals'),
    ('elefante', 'el', 'elephant', 'El elefante es gris.', 'The elephant is gray.', 'animals'),
    ('araña', 'la', 'spider', 'La araña es muy pequeña.', 'The spider is very small.', 'animals'),

    # 2. Food & Drinks (18)
    ('agua', 'el', 'water', 'Yo quiero agua fría.', 'I want cold water.', 'food'),
    ('pan', 'el', 'bread', 'El pan está fresco.', 'The bread is fresh.', 'food'),
    ('pasta', 'la', 'pasta', 'Quiero pasta sin queso.', 'I want pasta without cheese.', 'food'),
    ('leche', 'la', 'milk', 'La niña bebe leche.', 'The girl drinks milk.', 'food'),
    ('queso', 'el', 'cheese', 'Ella come queso y pan.', 'She eats cheese and bread.', 'food'),
    ('manzana', 'la', 'apple', 'Ella come una manzana.', 'She eats an apple.', 'food'),
    ('carne', 'la', 'meat', 'Él come carne hoy.', 'He eats meat today.', 'food'),
    ('sopa', 'la', 'soup', 'La sopa está caliente.', 'The soup is hot.', 'food'),
    ('arroz', 'el', 'rice', 'Como arroz con pollo.', 'I eat rice with chicken.', 'food'),
    ('papa', 'la', 'potato', 'La papa es grande.', 'The potato is big.', 'food'),
    ('limón', 'el', 'lemon', 'El limón es amarillo.', 'The lemon is yellow.', 'food'),
    ('tomate', 'el', 'tomato', 'El tomate es rojo.', 'The tomato is red.', 'food'),
    ('huevo', 'el', 'egg', 'Ella come un huevo.', 'She eats an egg.', 'food'),
    ('cebolla', 'la', 'onion', 'La cebolla está en la mesa.', 'The onion is on the table.', 'food'),
    ('fresa', 'la', 'strawberry', 'La fresa es dulce.', 'The strawberry is sweet.', 'food'),
    ('jugo', 'el', 'juice', 'Tú bebes jugo de naranja.', 'You drink orange juice.', 'food'),
    ('té', 'el', 'tea', 'Quiero una taza de té.', 'I want a cup of tea.', 'food'),
    ('café', 'el', 'coffee', 'Ella bebe café con leche.', 'She drinks coffee with milk.', 'food'),

    # 3. Home & Kitchen (16)
    ('casa', 'la', 'house', 'Miro hacia mi casa.', 'I look toward my house.', 'home'),
    ('puerta', 'la', 'door', 'La puerta es azul.', 'The door is blue.', 'home'),
    ('ventana', 'la', 'window', 'La ventana está abierta.', 'The window is open.', 'home'),
    ('cama', 'la', 'bed', 'El niño duerme en la cama.', 'The boy sleeps on the bed.', 'home'),
    ('mesa', 'la', 'table', 'El libro está en la mesa.', 'The book is on the table.', 'home'),
    ('silla', 'la', 'chair', 'La silla es de madera.', 'The chair is made of wood.', 'home'),
    ('sofá', 'el', 'sofa', 'El sofá está en la sala.', 'The sofa is in the living room.', 'home'),
    ('lámpara', 'la', 'lamp', 'Es mi lámpara nueva.', 'It is my new lamp.', 'home'),
    ('cocina', 'la', 'kitchen', 'Preparamos comida en la cocina.', 'We prepare food in the kitchen.', 'home'),
    ('baño', 'el', 'bathroom', 'Limpio el baño hoy.', 'I clean the bathroom today.', 'home'),
    ('horno', 'el', 'oven', 'El pan está en el horno.', 'The bread is in the oven.', 'home'),
    ('escritorio', 'el', 'desk', 'El libro está en el escritorio.', 'The book is on the desk.', 'home'),
    ('espejo', 'el', 'mirror', 'El espejo es grande.', 'The mirror is big.', 'home'),
    ('plato', 'el', 'plate', 'El plato está limpio.', 'The plate is clean.', 'home'),
    ('cuchara', 'la', 'spoon', 'La cuchara está con la sopa.', 'The spoon is with the soup.', 'home'),
    ('cuchillo', 'el', 'knife', 'El cuchillo está en la cocina.', 'The knife is in the kitchen.', 'home'),

    # 4. Clothing & Style (16)
    ('camisa', 'la', 'shirt', 'Tu camisa es blanca.', 'Your shirt is white.', 'clothing'),
    ('zapato', 'el', 'shoe', 'Mi zapato es verde.', 'My shoe is green.', 'clothing'),
    ('abrigo', 'el', 'coat', 'Llevo mi abrigo hoy.', 'I wear my coat today.', 'clothing'),
    ('sombrero', 'el', 'hat', 'Tu sombrero es gris.', 'Your hat is gray.', 'clothing'),
    ('corbata', 'la', 'tie', 'Mi corbata es naranja.', 'My tie is orange.', 'clothing'),
    ('traje', 'el', 'suit', 'Su traje es oscuro.', 'His suit is dark.', 'clothing'),
    ('falda', 'la', 'skirt', 'La falda es azul.', 'The skirt is blue.', 'clothing'),
    ('botas', 'las', 'boots', 'Mis botas son negras.', 'My boots are black.', 'clothing'),
    ('ropa', 'la', 'clothes', 'Mi ropa está limpia.', 'My clothes are clean.', 'clothing'),
    ('vestido', 'el', 'dress', 'Mi vestido es rojo.', 'My dress is red.', 'clothing'),
    ('pantalones', 'los', 'pants', 'Sus pantalones son grises.', 'His pants are gray.', 'clothing'),
    ('suéter', 'el', 'sweater', 'Es mi suéter favorito.', 'It is my favorite sweater.', 'clothing'),
    ('cinturón', 'el', 'belt', 'El cinturón es negro.', 'The belt is black.', 'clothing'),
    ('cartera', 'la', 'wallet', 'Tengo mi cartera aquí.', 'I have my wallet here.', 'clothing'),
    ('paraguas', 'el', 'umbrella', 'Necesito mi paraguas hoy.', 'I need my umbrella today.', 'clothing'),
    ('reloj', 'el', 'watch', 'Tienes un reloj nuevo.', 'You have a new watch.', 'clothing'),

    # 5. People & Roles (16)
    ('hombre', 'el', 'man', 'Él es un hombre amable.', 'He is a kind man.', 'people'),
    ('mujer', 'la', 'woman', 'La mujer lee un libro.', 'The woman reads a book.', 'people'),
    ('niño', 'el', 'boy', 'El niño estudia mucho.', 'The boy studies a lot.', 'people'),
    ('niña', 'la', 'girl', 'La niña dibuja una casa.', 'The girl draws a house.', 'people'),
    ('hermano', 'el', 'brother', 'Mi hermano vive aquí.', 'My brother lives here.', 'people'),
    ('hermana', 'la', 'sister', 'Mi hermana tiene un trabajo.', 'My sister has a job.', 'people'),
    ('abuelo', 'el', 'grandfather', 'Mi abuelo cocina bien.', 'My grandfather cooks well.', 'people'),
    ('abuela', 'la', 'grandmother', 'Mi abuela bebe té.', 'My grandmother drinks tea.', 'people'),
    ('tío', 'el', 'uncle', 'Mi tío trabaja lejos.', 'My uncle works far away.', 'people'),
    ('tía', 'la', 'aunt', 'Mi tía es médica.', 'My aunt is a doctor.', 'people'),
    ('doctor', 'el', 'doctor', 'El doctor ayuda mucho.', 'The doctor helps a lot.', 'people'),
    ('maestro', 'el', 'teacher', 'El maestro lee un libro.', 'The teacher reads a book.', 'people'),
    ('policía', 'el', 'police officer', 'El policía cuida la ciudad.', 'The police officer guards the city.', 'people'),
    ('cocinero', 'el', 'chef', 'El cocinero prepara la cena.', 'The chef prepares dinner.', 'people'),
    ('rey', 'el', 'king', 'El rey vive en el palacio.', 'The king lives in the palace.', 'people'),
    ('reina', 'la', 'queen', 'La reina lleva corona.', 'The queen wears a crown.', 'people'),

    # 6. City, Travel & Objects (16)
    ('libro', 'el', 'book', 'Es un libro nuevo.', 'It is a new book.', 'travel_objects'),
    ('diario', 'el', 'newspaper', 'Leo el diario hoy.', 'I read the newspaper today.', 'travel_objects'),
    ('carta', 'la', 'letter', 'Escribo una carta larga.', 'I write a long letter.', 'travel_objects'),
    ('televisión', 'la', 'television', 'Veo noticias en la televisión.', 'I watch news on television.', 'travel_objects'),
    ('dinero', 'el', 'money', 'Guardo dinero en la cartera.', 'I keep money in the wallet.', 'travel_objects'),
    ('teléfono', 'el', 'phone', 'Mi teléfono es grande.', 'My phone is big.', 'travel_objects'),
    ('llaves', 'las', 'keys', 'Busco las llaves de casa.', 'I look for the house keys.', 'travel_objects'),
    ('botella', 'la', 'bottle', 'Es mi botella de agua.', 'It is my bottle of water.', 'travel_objects'),
    ('vaso', 'el', 'drinking glass', 'Es un vaso con agua.', 'It is a glass with water.', 'travel_objects'),
    ('estación', 'la', 'train station', 'Voy a la estación central.', 'I go to the central station.', 'travel_objects'),
    ('piscina', 'la', 'swimming pool', 'Nado en la piscina.', 'I swim in the swimming pool.', 'travel_objects'),
    ('coche', 'el', 'car', 'El coche es rojo.', 'The car is red.', 'travel_objects'),
    ('avión', 'el', 'airplane', 'El avión vuela alto.', 'The airplane flies high.', 'travel_objects'),
    ('hotel', 'el', 'hotel', 'El hotel es grande.', 'The hotel is big.', 'travel_objects'),
    ('hospital', 'el', 'hospital', 'El hospital está cerca.', 'The hospital is nearby.', 'travel_objects'),
    ('museo', 'el', 'museum', 'Visitamos el museo hoy.', 'We visit the museum today.', 'travel_objects'),
]


def ascii_slug(text: str) -> str:
    norm = unicodedata.normalize('NFKD', text)
    return ''.join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def main():
    assert len(RAW_WORDS) == 100, f'Expected 100 words, got {len(RAW_WORDS)}'
    total_cnt = Counter()
    total_cor = Counter()
    rt_cnt = Counter()
    ls_cnt = Counter()

    with TRAIN_PATH.open(encoding='utf-8') as handle:
        for line in handle:
            ex = json.loads(line)
            assert ex['split'] == 'train'
            fmt = ex['source_format']
            for tok in ex['tokens']:
                wk = tok['word_key']
                total_cnt[wk] += 1
                total_cor[wk] += tok['correct']
                if fmt == 'reverse_translate':
                    rt_cnt[wk] += 1
                else:
                    ls_cnt[wk] += 1

    words_out = []
    seen_ids = set()
    seen_keys = set()
    for word_key, article, english, ex_es, ex_en, topic_id in RAW_WORDS:
        slug = ascii_slug(word_key)
        assert slug not in seen_ids, f'Duplicate id {slug}'
        assert word_key not in seen_keys, f'Duplicate word_key {word_key}'
        seen_ids.add(slug)
        seen_keys.add(word_key)

        c = int(total_cnt[word_key])
        assert c >= 15, f'Low TRAIN count for {word_key}: {c}'
        rt = int(rt_cnt[word_key])
        ls = int(ls_cnt[word_key])
        assert rt >= 5 and ls >= 3, f'Modality imbalance for {word_key}: rt={rt}, ls={ls}'

        words_out.append({
            'id': slug,
            'word_key': word_key,
            'target_word': word_key,
            'article': article,
            'english': english,
            'topic_id': topic_id,
            'example_es': ex_es,
            'example_en': ex_en,
            'audio': f'/static/audio_es/{slug}.wav',
            'image': f'/static/visual_es/{slug}.svg',
            'train_stats': {
                'total_count': c,
                'reverse_translate_count': rt,
                'listen_count': ls,
                'train_accuracy': round(total_cor[word_key] / c, 4),
            },
        })

    topic_counts = Counter(w['topic_id'] for w in words_out)
    assert set(topic_counts) == {t['id'] for t in TOPICS}
    payload = {
        'version': 3,
        'language_pair': 'en_to_es',
        'source_dataset': 'slam_es_en_500 (TRAIN verified)',
        'topics': TOPICS,
        'words': words_out,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    min_n = min(w['train_stats']['total_count'] for w in words_out)
    med_n = sorted(w['train_stats']['total_count'] for w in words_out)[50]
    max_n = max(w['train_stats']['total_count'] for w in words_out)
    print(json.dumps({
        'words': len(words_out),
        'topics': dict(topic_counts),
        'train_count_min': min_n,
        'train_count_median': med_n,
        'train_count_max': max_n,
        'all_100_verified_in_train': True,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
