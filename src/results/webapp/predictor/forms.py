from django import forms
from django.conf import settings

# The values below match the categories the model was trained on (metadata_features in your run's config.json:
# sex_female / sex_male / sex_unknown and the anatom_site_general_* columns).
SEX_CHOICES = [("", "Select..."), ("female", "Female"), ("male", "Male"), ("unknown", "Prefer not to say")]
SITE_CHOICES = [
    ("", "Select..."),
    ("head/neck", "Head / neck"),
    ("anterior torso", "Anterior torso (front)"),
    ("posterior torso", "Posterior torso (back)"),
    ("lateral torso", "Lateral torso (side)"),
    ("upper extremity", "Upper extremity (arm)"),
    ("lower extremity", "Lower extremity (leg)"),
    ("palms/soles", "Palms / soles"),
    ("oral/genital", "Oral / genital"),
    ("unknown", "Not sure"),
]


class LesionForm(forms.Form):
    image = forms.ImageField(label="Lesion photo")
    sex = forms.ChoiceField(label="Sex", choices=SEX_CHOICES)
    age = forms.IntegerField(label="Age (years)", min_value=0, max_value=120, required=False,
                             help_text="Optional. Leave blank if unknown.")
    site = forms.ChoiceField(label="Lesion location", choices=SITE_CHOICES)

    def clean_image(self):
        image = self.cleaned_data["image"]
        if image.size > settings.MAX_UPLOAD_BYTES:
            raise forms.ValidationError("Image is larger than 10 MB.")
        return image

    def clean_sex(self):
        if not self.cleaned_data["sex"]:
            raise forms.ValidationError("Please choose an option.")
        return self.cleaned_data["sex"]

    def clean_site(self):
        if not self.cleaned_data["site"]:
            raise forms.ValidationError("Please choose an option.")
        return self.cleaned_data["site"]
