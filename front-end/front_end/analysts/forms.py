from django import forms

class PredictForm(forms.Form):
    css_file = forms.FileField(required=False)
    xlsx_file = forms.FileField(required=False)
    text_input = forms.CharField(required=False, widget=forms.Textarea)

    def clean(self):
        cleaned_data = super().clean()
        if not (cleaned_data.get('css_file') or cleaned_data.get('xlsx_file') or cleaned_data.get('text_input')):
            raise forms.ValidationError("Debe ingresar un archivo o una opinión.")
        return cleaned_data
    

class PredictFormRe(forms.Form):
    css_file = forms.FileField(required=False)
    xlsx_file = forms.FileField(required=False)

    def clean(self):
        cleaned_data = super().clean()
        if not (cleaned_data.get('css_file') or cleaned_data.get('xlsx_file') ):
            raise forms.ValidationError("Debe ingresar un archivo o una opinión.")
        return cleaned_data

