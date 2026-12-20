"""Hand-written Cardano-themed children's stories (TinyStories style), with slots.

Slots: {name} {name2} child names, {he}/{his}/{him} pronouns of {name}, {animal}, {adj} (a feeling/trait),
{place}, {thing}. expand() fills them many ways and emits TinyStories-Instruct style records:
words: <three words that appear in the story>, features: <features>, story: <text>.
No real people; no claims about prices or investing.
"""
import random

NAMES = [("lily", "she", "her", "her"), ("tom", "he", "his", "him"), ("mia", "she", "her", "her"),
         ("ben", "he", "his", "him"), ("sue", "she", "her", "her"), ("max", "he", "his", "him"),
         ("anna", "she", "her", "her"), ("tim", "he", "his", "him"), ("lucy", "she", "her", "her"),
         ("sam", "he", "his", "him")]
ANIMALS = ["dragon", "cat", "dog", "bunny", "bird", "fox", "bear", "frog", "owl", "turtle", "mouse", "duck"]
ADJS = ["brave", "kind", "curious", "shy", "happy", "silly", "gentle", "clever", "patient", "proud"]
PLACES = ["park", "forest", "garden", "beach", "hill", "village", "meadow", "castle"]
THINGS = ["ball", "kite", "hat", "cake", "toy", "box", "book", "drum", "flower", "key"]

# (features, slot words used besides the theme word, theme words, text)
STORIES = [
("Dialogue", ["animal", "adj"], ["cardano", "block"],
"""Once upon a time, there was a little block named Cardano. Every day, Cardano carried shiny coins called ada to all his friends.
One day, a {adj} {animal} came to see him. "Can I help you carry the coins?" asked the {animal}.
"Yes, please!" said Cardano. "But we must be careful. Every coin must go to the right friend."
The {animal} and Cardano worked all day. They checked every coin two times. When the sun went down, every friend had the right coins.
"Thank you," said Cardano. "You are a very {adj} friend." The {animal} smiled. It was the best day ever."""),

("MoralValue", ["name", "thing"], ["wallet", "ada"],
"""{name} had a little wallet. Inside the wallet were ten shiny ada. {he} kept the wallet safe under {his} {thing}.
One day, a stranger said, "Tell me the secret words of your wallet, and I will give you more ada!"
{name} thought hard. Mom always said, "Never tell anyone your secret words."
"No, thank you," said {name}. The stranger walked away, sad.
Later, {name} told Mom. Mom gave {him} a big hug. "You were very smart," she said. "Your secret words are only for you."
The moral of the story is: keep your secrets safe, and you will keep your treasure safe."""),

("Dialogue", ["animal", "place"], ["cardano", "turtle"],
"""In a big {place}, there lived a slow turtle and a fast {animal}. The {animal} liked to run and rush. The turtle liked to look and check.
"Let us build a road to the city of Cardano," said the {animal}. The {animal} ran and put down stones very fast. But the stones were not straight, and they fell down.
The turtle went slowly. It looked at every stone. It checked it once, then twice. Its road was strong and straight.
"Your road is slow," said the {animal}. "But it does not fall down."
"Slow and careful wins," said the turtle. Together, they walked on the strong road all the way to Cardano."""),

("Twist", ["name", "animal"], ["block", "ada"],
"""{name} wanted to see where the ada coins went. {he} followed one shiny coin out of the house.
The coin jumped into a little block. The block was full of coins and notes. Then the block joined a long line of blocks.
"Where are you going?" asked {name}.
"We are the chain!" said the blocks. "We remember everything, so no one can cheat."
{name} looked closer. At the end of the line was a tiny {animal}, writing down every coin in a big book.
"Who are you?" asked {name}. The {animal} smiled. "I am the one who checks," it said. "And I never sleep." """),

("BadEnding", ["name", "thing"], ["wallet", "cardano"],
"""{name} had a red wallet full of ada from Cardano. {he} wanted to show everyone.
{he} put the wallet on top of {his} {thing} in the middle of the street. "Look at my coins!" {he} said.
A tricky crow flew down from a tree. It took the wallet in its beak and flew far, far away.
{name} cried and cried. {he} looked everywhere, but the wallet was gone.
From that day, {name} never showed off {his} wallet again. But the crow had lots of shiny coins in its nest."""),

("Dialogue, Foreshadowing", ["animal", "adj"], ["stake", "pool"],
"""Near the river, there was a stake pool. Many little coins lived there together, and the pool kept the chain strong.
A {adj} {animal} came to the pool. "Why do you all stay together?" it asked.
"When we stay together, we help the chain make new blocks," said a little coin. "And the chain gives us a gift."
The {animal} wanted to help too. It put its own coin into the pool.
The next day, the coin was still there, and next to it was a tiny new coin. "A gift!" said the {animal}.
It was so {adj} that it danced all around the stake pool."""),

("MoralValue", ["name", "name2"], ["cardano", "vote"],
"""In the town of Cardano, everyone could vote. One day, {name} and {name2} had to choose a new color for the big bridge.
{name} wanted blue. {name2} wanted yellow. They began to fight.
"Stop," said an old owl. "In Cardano, we do not fight. We vote, and we listen."
Everyone in town put a little stone in a blue box or a yellow box. The yellow box had more stones.
{name} was sad at first. Then {name} smiled. "Yellow is pretty too," {he} said.
The moral of the story is: when we vote and listen, everyone has a voice."""),

("Dialogue", ["name", "place"], ["lovelace", "ada"],
"""{name} found a tiny, tiny coin in the {place}. It was so small that {he} could hardly see it.
"What are you?" asked {name}.
"I am a lovelace," said the tiny coin. "I am the smallest part of an ada. It takes a million of me to make one ada."
"A million!" said {name}. "That is so many!"
"Yes," said the lovelace. "But every big thing is made of small things."
{name} put the lovelace in {his} pocket. {he} felt rich, even with just one tiny coin."""),

("Conflict", ["animal", "thing"], ["contract", "cardano"],
"""A {animal} and a goat wanted to share a {thing}. But they did not trust each other.
"I will give you my apples if you give me the {thing}," said the goat.
"But what if you keep the apples?" asked the {animal}.
So they went to Cardano and wrote a smart contract. The contract said: "The {thing} moves only when the apples move."
The goat put in the apples. The {animal} put in the {thing}. The contract checked, and then it swapped them at the same time.
"No one can cheat!" said the {animal}. They were friends after all."""),

("Dialogue, Twist", ["name", "animal"], ["robot", "cardano"],
"""{name} built a little robot and put it inside Cardano. The robot could only say one word at a time.
"Tell me a story," said {name}.
The robot thought for a long time. Then it said: "Once."
{name} waited. A new block came. "Upon," said the robot.
Another block came. "A," said the robot. Then, "time."
{name} laughed. "This will take all day!"
"Yes," said the robot, "but every word is true, and every block remembers it."
At the end of the day, the robot had told a story about a {animal}. It was the slowest story ever, and the best."""),

("MoralValue, Dialogue", ["name", "adj"], ["block", "chain"],
"""{name} wanted to change something in the chain. {he} had a sticker that said, "I won."
"Can I put my sticker on that old block?" {name} asked.
"No," said the chain. "Every block is locked to the block after it. If you change one, everyone will see."
{name} felt {adj}. "Then nobody can lie?" {he} asked.
"Nobody," said the chain. "Not even me."
{name} put the sticker on {his} own shirt instead. The moral of the story is: the truth is strong when everyone can check it."""),

("Foreshadowing", ["animal", "place"], ["cardano", "node"],
"""Far away, in a quiet {place}, there was a little node. A node is a small house that keeps a copy of Cardano.
Every night, the {animal} who lived there turned on the light. "I must keep watch," it said.
One night, there was a big storm. Many lights went out all over the world.
But the little node in the {place} kept its light on. Other nodes saw it and said, "Cardano is still here!"
In the morning, the sun came out. All the lights came back on. The {animal} yawned and went to sleep, happy."""),

("Dialogue", ["name", "thing"], ["ada", "wallet"],
"""{name} and Dad went to the market. Dad had a wallet with ada inside.
"Can I buy a {thing}?" asked {name}.
"Let us check the price," said Dad. The {thing} cost two ada.
{name} pressed the button on the wallet. The wallet asked, "Are you sure?"
"Yes!" said {name}. Beep! The coins went to the shop.
"Thank you," said the shopkeeper, and gave {name} the {thing}. {name} held it tight all the way home."""),

("BadEnding, MoralValue", ["animal", "adj"], ["coin", "cardano"],
"""A {adj} {animal} found a fake coin. It looked shiny, but it was not real.
"I will give this to the shop in Cardano and get a cake," it said.
But the shop checked the coin with the chain. The chain said, "This coin is not real."
The shopkeeper shook her head. "No cake for you," she said.
The {animal} went home hungry. It learned that you cannot trick the chain, because the chain always checks."""),

("Dialogue", ["name", "name2"], ["cardano", "block"],
"""{name} and {name2} played a game called Block Builder. Each time one of them finished a block, they shouted, "Cardano!"
{name} built a block with a red roof. {name2} built a block on top with a blue door.
"Your block holds my block," said {name2}.
"And your block keeps mine safe," said {name}.
They built more and more blocks until the tower was taller than Dad.
"It is a chain of blocks!" said Mom. Everyone clapped."""),

("Twist", ["name", "place"], ["ada", "lovelace"],
"""{name} was walking in the {place} when {he} heard a soft voice. "Help me count!"
It was a little girl named Ada, with a big pile of tiny coins. "These are lovelace," she said. "I need one million to make one ada."
{name} sat down. "One, two, three..." They counted all day.
When the stars came out, they had counted only one thousand.
"We will never finish!" said {name}.
Ada laughed. "That is why the chain counts for us," she said. She pressed one button, and the pile became one shiny ada."""),

("Dialogue", ["animal", "adj"], ["cardano", "epoch"],
"""Every five days, the town of Cardano had a party called the epoch party.
A {adj} {animal} asked, "Why do we have a party every five days?"
"Because that is when the chain gives gifts to everyone who helped," said Grandma.
The {animal} had helped to keep a node running. When the party came, it got a small gift.
"I helped, and the chain remembered!" it said.
The {animal} danced with everyone until the moon came up."""),

("MoralValue", ["name", "thing"], ["cardano", "share"],
"""{name} had a big {thing}, and {his} friends had none. {name} did not want to share.
That night, {name} dreamed of Cardano, a town where everyone shared. In the dream, every coin was counted, and nobody took more than their part.
In the morning, {name} took the {thing} outside. "Let us play together," {he} said.
{his} friends cheered. They played until lunch time.
The moral of the story is: sharing makes everyone richer."""),

("Dialogue, Conflict", ["animal", "place"], ["wallet", "key"],
"""A {animal} lost the key to its wallet in the {place}.
"Without my key, I cannot use my ada," it cried.
A wise owl came down. "Did you write your secret words on paper and hide them?" asked the owl.
"Yes!" said the {animal}. "They are in a box under my bed."
It ran home and found the paper. It read the secret words, and the wallet opened again.
"Always keep your secret words safe," said the owl. The {animal} nodded and hugged its wallet."""),

("Foreshadowing, Dialogue", ["name", "animal"], ["cardano", "dragon"],
"""Once upon a time, a dragon wanted to take all the coins in Cardano. It flew over the town and roared.
{name} was not scared. {he} had a plan, and a little {animal} to help.
"Dragon," said {name}, "you can take the coins, but only if the chain says yes."
The dragon tried to grab the coins. But the chain said, "These coins are not yours." The coins would not move.
The dragon was surprised. "Then how do I get coins?" it asked.
"You can help," said the {animal}. So the dragon kept the town warm in winter, and the chain paid it fair and square."""),

("Dialogue", ["name", "adj"], ["cardano", "test"],
"""Before the new bridge in Cardano was opened, the builders did a test.
"Why test it?" asked {name}. "It looks fine."
"Looking is not enough," said the builder. "We must check it with math, and test it again and again."
They rolled big rocks over the bridge. They poured water on it. They let the wind blow.
The bridge did not shake at all. {name} felt {adj}.
"Now it is ready," said the builder. Everyone walked across, and the bridge stayed strong for a hundred years."""),

("Twist", ["animal", "thing"], ["block", "cardano"],
"""A little {animal} lived inside a block in Cardano. Every block had one helper who wrote things down.
One day, the {animal} wrote: "A girl gave her friend a {thing}."
Then the block was full, and a new block came. The {animal} waved goodbye.
"Will you forget me?" it asked the new block.
"Never," said the new block. "I hold your name inside me, and the next block will hold mine."
The {animal} smiled. It was small, but it would be remembered forever."""),

("Dialogue, MoralValue", ["name", "name2"], ["ada", "save"],
"""{name} had five ada. {name2} had five ada too.
{name2} spent all five on candy in one day. {name} put {his} ada in a safe place and waited.
At the end of the week, {name2} had no ada and no candy.
{name} still had five ada, and a small gift from the chain for keeping it safe.
"How did you do that?" asked {name2}.
"I waited," said {name}. "Being patient is a kind of magic." The two friends shared a cake."""),

("Dialogue", ["animal", "place"], ["cardano", "hydra"],
"""In the {place} near Cardano lived a friendly hydra with many heads.
"Why do you have so many heads?" asked a little {animal}.
"So I can do many things at once," said the hydra. "One head counts coins, one head carries notes, and one head sings."
The {animal} laughed. "Can you help me carry my letters?"
"Of course," said the hydra. Each head took one letter, and they were all done in a flash.
"Many heads are faster than one," said the {animal}. They became best friends."""),

("BadEnding", ["name", "place"], ["wallet", "secret"],
"""{name} wrote the secret words of {his} wallet on a big sign and put it in the {place}.
"Now I will never forget them," {he} said.
But a sneaky fox read the sign. That night, the fox used the secret words and took all the ada.
In the morning, the wallet was empty.
{name} learned a hard lesson. A secret is only a secret if you keep it."""),

("Dialogue", ["name", "thing"], ["cardano", "gift"],
"""It was {name}'s birthday. Grandpa sent a gift through Cardano.
"How did it get here so fast?" asked {name}.
"The chain carried it," said Mom. "It went from Grandpa's wallet to yours in one block."
{name} opened the wallet. Inside was a picture of a {thing} and a little note: "Happy birthday!"
"The note will stay in the chain forever," said Mom.
{name} smiled. "Then I can read it again when I am old," {he} said."""),

("Conflict, Dialogue", ["animal", "adj"], ["cardano", "rule"],
"""A {adj} {animal} wanted to change a rule in Cardano. "Everyone should get a cookie every day," it said.
Some friends said yes. Some friends said no.
"Then we will all vote," said the old turtle. "That is the rule for changing rules."
Everyone voted. Most friends said yes.
So the rule was changed, and everyone got a cookie every day. Even the friends who said no.
"Rules are fair when everyone can help make them," said the turtle, and ate its cookie slowly."""),

("Dialogue", ["name", "animal"], ["cardano", "explorer"],
"""{name} liked to look at Cardano with a magic glass called an explorer.
"What can you see?" asked {his} pet {animal}.
"I can see every block," said {name}. "This one has a coin going to a shop. This one has a love letter."
"Can you see a story?" asked the {animal}.
{name} looked and looked. There, in a new block, was a little story about a {animal}.
"It is about you!" laughed {name}. The {animal} wagged with joy."""),

("MoralValue", ["name", "adj"], ["cardano", "check"],
"""A man came to town and said, "Give me one ada, and tomorrow I will give you ten!"
Many people gave him coins. But {name} was {adj} and wise. "Let me check first," {he} said.
{name} looked at the chain. The man had taken many coins, but he had never given any back.
{name} told everyone. "Do not trust, check!" {he} said.
The man ran away, and the town got their coins back.
The moral of the story is: when something sounds too good to be true, check it first."""),

("Dialogue, Twist", ["animal", "place"], ["cardano", "story"],
"""A little {animal} in the {place} asked Cardano, "Can you tell me a story?"
Cardano thought, one block at a time. "Once upon a time, there was a little {animal} in a {place}."
"That is me!" said the {animal}.
"It was very curious, and it asked a big chain for a story," said Cardano.
The {animal} giggled. "You are telling my story!"
"Yes," said Cardano. "And now it is written in me forever." """),
]


def fill(text, slots):
    for k, v in slots.items():
        text = text.replace("{" + k + "}", v)
    return text


def expand(n_per_story=24, seed=0):
    rng = random.Random(seed)
    out = []
    for feats, slot_words, themes, text in STORIES:
        for _ in range(n_per_story):
            (nm, he, his, him), (nm2, *_) = rng.sample(NAMES, 2)
            s = {"name": nm, "name2": nm2, "he": he, "his": his, "him": him,
                 "animal": rng.choice(ANIMALS), "adj": rng.choice(ADJS),
                 "place": rng.choice(PLACES), "thing": rng.choice(THINGS)}
            story = fill(text, s)
            story = ". ".join(p[:1].upper() + p[1:] if p else p for p in story.split(". "))
            words = [rng.choice(themes)] + [s[w] for w in slot_words]
            rng.shuffle(words)
            out.append(f"words: {', '.join(words)}\nfeatures: {feats.lower()}\nstory:\n{story.strip().lower()}")
    return out


if __name__ == "__main__":
    ex = expand()
    print(len(STORIES), "stories ->", len(ex), "examples\n")
    print(ex[0], "\n---\n", ex[-1])
